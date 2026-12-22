# Step 15 — Application Reliability, Correctness, Performance & Usability Report

**Official Project Title:**  
DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD

**Project Root:** `E:\GNSS`  
**Status:** Step 15 complete — all 5 reliability issues resolved without retraining frozen models, altering classification thresholds, or modifying any protected artifact. **PostgreSQL 18 remains awaiting user credentials in `.env` (existing SQLite fallback preserved untouched).**

---

## 1. Files Modified & Created

### Created
- `backend/app/services/inference_v2.py` — Missingness-aware physical gate provenance validator (`compute_expected_gate_masks`), transparent OSM display taxonomy (`apply_display_taxonomy`: `LOCAL_STREET`, `OTHER_ROAD`), and `predict_dataframe_step15` wrapper around unmodified frozen Step 12 bundles.
- `backend/tests/test_step15_reliability.py` — Automated test suite (6 tests covering low-speed gating vs injected sensor dropout, residential/other taxonomy preserving `raw_ml_class`, chunked `20,000`-epoch loading & caps, single-HMM reuse, dashboard metadata, and full SHA-256 integrity across 20 protected artifacts).
- `reports/step15_application_reliability_report.md` *(this report)*
- `reports/step15_test_results.md`

### Modified
- `backend/app/services/pipeline_service.py` — Added `prepare_shared_context()`, `classify_with_context()`, `process_trajectory_multi()` (single HMM + shared feature extraction), chunked `load_sample_slice()` (`chunksize=25,000`, `MAX_SAMPLE_EPOCHS=100,000`, `MAX_UPLOAD_EPOCHS=100,000`, discarding `ref_*` during read), and Step 15 metadata in `model_catalog()`.
- `backend/app/core/storage.py` — Added 4 optional Step 15 columns (`raw_ml_class`, `expected_gated_missing_count`, `unexpected_missing_count`, `missingness_status`) with idempotent additive migration, batched `save_run(..., batch_size=1000)`, external `save_raw_csv_cache()` helper, `LOCAL_STREET`/`OTHER_ROAD` summary totals, and anchor-weighted pooled summary metrics.
- `backend/sql/postgres_schema.sql` — Added Step 15 columns and idempotent `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` statements for PostgreSQL 18.
- `backend/app/main.py` — Raised `POST /api/samples/load/{trajectory_id}` safe bound from `15,000` to `100,000`, added `_persist_trajectory_df()` (`disk_csv` cache above `15,000` epochs with `<= 1,200`-point DB preview), switched `POST /api/process-trajectory` to `process_trajectory_multi()`, updated `CLASS_TIE_PRIORITY`, and surfaced `hmm_runs_executed`, `context_digest`, `shared_timings`, and `inference_sec_by_tier`.
- `backend/app/static/index.html` — Added `LOCAL_STREET` (`#2dd4bf`) and `OTHER_ROAD` (`#64748b`) legend/styles/bars, raised `maxEpochs` UI cap to `100,000`, and displayed `Raw ML Class`, `Missingness` status (`expected` vs `unexpected` NaNs), and shared HMM run count.
- `backend/tests/test_step13_pipeline.py` — Minimal 2-line update extending `VALID_CLASSES` to include `LOCAL_STREET`/`OTHER_ROAD` while strictly asserting `raw_ml_class` remains within the original 4 Step 12 classes.

### Explicitly Untouched / Protected
- All 3 Step 12 frozen `.joblib` models + `seattle_final_models_manifest_v1.json`
- `scripts/predict_road_class.py`, `scripts/build_seattle_gnss_features_v2.py`, `scripts/run_seattle_map_matching.py`
- All original GNSS datasets, human-verified labels, exploratory models, and prior reports
- `data/runtime/gnss_app_local.db` (Step 13 DB) and `data/runtime/step14_full_validation.db` (Step 14 DB)

---

## 2. Issues Fixed & Engineering Design

### 2.1 Low-Speed Heading-Gated Missing Feature Handling
- **Root cause found in Step 14:** `5,836 / 5,848` (`99.79%`) of `Set F`'s `insufficient_valid_features` abstentions occurred at stopped/red-light epochs (`median speed = 0.02 m/s`, `p75 = 0.04 m/s`, `p95 = 1.18 m/s`) with **zero** non-gated missing features. Those `11` heading/chord/grade features (`cog_rate_1s/3s`, `cog_circ_std_5s/10s`, `road_grade_5s`, `tortuosity_3s/10s`, `cog_consistency_5s_10s`, `cog_rate_ratio_1s_3s`, `straightness_10s`, `cog_rate_p90_10s`) exceeded `MAX_MISSING_FRACTION = 0.20` in `Set A` (`11/46`) and `Set F` (`11/50 = 22.0%`), but stayed below `20%` in `Set G` (`11/60 = 18.3%`).
- **Fix (without weakening `MAX_MISSING_FRACTION = 0.20` or modifying frozen models):** `compute_expected_gate_masks()` evaluates exact physical speed/displacement gates and raw sensor channel presence (`prec_cog_deg`, `prec_alt_m`, `prec_sog_mps`) directly from the raw precision trajectory:
  - Post-startup (`epoch_idx >= 100`) NaNs whose gate was **physically unsatisfied** and whose underlying raw sensor channel was **present** are tagged `expected_gated_missing_count` (`missingness_status = "low_speed_gated"`), scored via the frozen pipeline's internal `SimpleImputer(strategy="median")`, and **honestly capped at `confidence_level = "medium"`** (never `"high"`).
  - **Startup incomplete windows (`epoch_idx < 100`)** with `> 20%` missing remain `UNCERTAIN` (`startup_incomplete`).
  - **Genuine sensor dropouts** (e.g., `prec_cog_deg = NaN` while moving `>= 1.5 m/s`, core speed missing, or unexpected missing fraction `> 20%`) **still emit `UNCERTAIN` (`unexpected_missing`)**.
- **Bug caught during Step 15 implementation:** Fixed `PROJECT_ROOT` resolution inside `backend/app/services/inference_v2.py` (initially `parents[2]` resolved to `backend/` instead of `E:\GNSS`; switched to `from app.config import PROJECT_ROOT`).

### 2.2 Transparent Residential / Non-Service Display Taxonomy
- **Root cause:** Frozen Step 12 `is_urban_arterial_context()` only covered `{"primary", "secondary", "tertiary"}`, causing `residential` anchors (`n = 1,161`) and `primary_link` (`n = 1`) to be displayed as `SERVICE_ROAD`.
- **Fix:** Added pure post-processing `apply_display_taxonomy()` after frozen ensemble inference while **storing `raw_ml_class`, `prob_highway`, `prob_service_road`, and `model_agreement_count` untouched**:
  - `raw_ml_class == "SERVICE_ROAD"` on `residential` / `living_street` → **`LOCAL_STREET`** (`osm_<tag>_local_street(raw_ml=SERVICE_ROAD)`).
  - `raw_ml_class == "SERVICE_ROAD"` on `unclassified` / `road` / `primary_link` / `secondary_link` / `tertiary_link` → **`OTHER_ROAD`**.
  - Never overrides `UNCERTAIN` from ensemble disagreement, startup incomplete windows, or unexpected sensor dropouts.
  - True `service` roads remain `SERVICE_ROAD`; `motorway` / `motorway_link` remain exact frozen ML outputs.

### 2.3 Safe Large-Trajectory Processing
- Upgraded `load_sample_slice()` to **chunked streaming CSV reads** (`chunksize=25,000`, `usecols=RAW_SAMPLE_COLS`), dropping `ref_*` immediately during ingestion.
- Raised API sample cap safely from `15,000` to **`MAX_SAMPLE_EPOCHS = 100,000`** (covers all four complete Seattle trajectories up to `85,561` epochs while still rejecting `100,001` with `422`).
- Added **`MAX_UPLOAD_EPOCHS = 100,000`** validation inside `parse_and_validate_gnss_df()` (alongside the existing `50 MB` upload byte cap).
- Above `15,000` epochs, full validated trajectories are persisted verbatim as CSV under `repo.raw_cache_dir` (`raw_storage_mode = "disk_csv"`, zero epochs dropped) while DB `raw_points_json` stores a compact `<= 1,200`-point map preview.
- Batched `save_run()` anchor inserts (`batch_size=1,000`) inside a single transaction.

### 2.4 Eliminated Repeated HMM & Feature Computation
- Extracted `prepare_shared_context()` + `classify_with_context()` + `process_trajectory_multi()` and wired `POST /api/process-trajectory` to execute GNSS feature extraction, physical gate masks, HMM Viterbi, nearest-road baseline, and OSM topology features **exactly once** per request (`hmm_runs_executed = 1`).
- Added deterministic SHA-256 `context_digest` proving `Set A`, `Set F`, and `Set G` receive identical anchors and matched OSM ways.

### 2.5 PostgreSQL 18 Status Inspection
- **What IS ready:** Windows service `postgresql-x64-18` is installed & running on `127.0.0.1:5432`; `psycopg==3.3.10`, `psycopg-binary==3.3.10`, and `sqlalchemy==2.1.10` are installed; `backend/sql/postgres_schema.sql` is updated for Step 15 (no PostGIS binary extension required).
- **What is missing:**
  1. `E:\GNSS\.env` does **not** exist (`POSTGRES_*` / `PG*` env vars are unset).
  2. Placeholder credentials fail live auth: `OperationalError: connection failed: connection to server at "127.0.0.1", port 5432 failed: FATAL: password authentication failed for user "gnss_user"`.
- No passwords were invented or changed; existing `sqlite_fallback` behavior (`data/runtime/gnss_app_local.db`) is preserved verbatim.

---

## 3. Before-and-After Performance & Classification Measurements

### 3.1 `compare_all_models=True` Latency (3× Independent Calls vs 1× Shared Context)

| Workload (`trajectory_01`) | Legacy (3× HMM) | Step 15 (1× Shared HMM) | Speedup | Time Saved |
|---|---:|---:|---:|---:|
| `2,500` epochs (`251` anchors) | `4.77 s` | **`1.80 s`** | **`2.65×`** | **`-62.2%`** |
| `10,000` epochs (`1,001` anchors) | `16.70 s` | **`6.49 s`** | **`2.57×`** | **`-61.1%`** |
| Full `306,214` epochs (all 4 × 3 models, traced) | `1,283.39 s` *(Step 14 model calls)* | **`636.27 s`** *(`522.27 s` shared + `114.00 s` inf)* | **`2.02×`** | **`-50.4%`** |

- **Chunked streaming load speed (all 4 complete trajectories):** `0.59 s` (`t1`), `0.63 s` (`t2`), `0.67 s` (`t3`), `0.74 s` (`t4`).
- **Peak Python heap (`tracemalloc`, full 306k run):** `509.49 MB` (Step 14) → **`109.96 MB`** (Step 15, **`4.6×` reduction**).

### 3.2 Full-Dataset (`30,625` 1 Hz Anchors) Classification: Before vs After (Unverified Prototype Outputs)

| Model | Mode | `HIGHWAY` | `SERVICE_ROAD` | `URBAN_ART` | `LOCAL_STREET` | `OTHER_ROAD` | `UNCERTAIN` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Set A** (46) | Step 14 legacy | 4,209 | 1,905 | 17,381 | 0 | 0 | **7,130 (23.3%)** |
| **Set A** (46) | Step 15 `raw_ml_class` | 4,209 | 3,012 | 22,898 | — | — | **506 (1.7%)** |
| **Set A** (46) | Step 15 `display_class` | 4,209 | 1,874 | 22,898 | **1,137** | **1** | **506 (1.7%)** |
| **Set F** (50, *Primary*) | Step 14 legacy | 4,533 | 1,977 | 17,922 | 0 | 0 | **6,193 (20.2%)** |
| **Set F** (50, *Primary*) | Step 15 `raw_ml_class` | 4,533 | 2,981 | 22,754 | — | — | **357 (1.2%)** |
| **Set F** (50, *Primary*) | Step 15 `display_class` | 4,533 | 1,846 | 22,754 | **1,134** | **1** | **357 (1.2%)** |
| **Set G** (60) | Step 14 legacy | 3,191 | 2,903 | 24,339 | 0 | 0 | **192 (0.6%)** |
| **Set G** (60) | Step 15 `raw_ml_class` | 3,191 | 2,903 | 24,339 | — | — | **192 (0.6%)** |
| **Set G** (60) | Step 15 `display_class` | 3,191 | 1,753 | 24,339 | **1,149** | **1** | **192 (0.6%)** |

- **Zero artificial `HIGHWAY` inflation:** `HIGHWAY` counts stayed **identical** across all 3 models (`4,209`, `4,533`, `3,191`).
- **Identical missingness accounting across all 3 models (`30,625` anchors):** `complete = 21,143`, `low_speed_gated = 9,442` (**all `9,442` confidence-capped at `<= "medium"`**), `startup_partial = 28`, `startup_incomplete = 12` (kept `UNCERTAIN`), `unexpected_missing = 0`.
- Remaining `UNCERTAIN` counts are strictly genuine ensemble disagreement/gate abstentions (`494` / `345` / `180`) plus the `12` startup-incomplete epochs (`4 × 3`).

---

## 4. Unresolved Issues & Limitations

1. **PostgreSQL 18 unauthenticated:** Requires user-created `gnss_user`/`gnss_map_matching` and `E:\GNSS\.env` before live PostgreSQL persistence can be tested.
2. **Pre-existing `backend/tests/test_health.py` error:** Scaffold async stub requires `pytest-asyncio` (not installed in `.venv`); `GET /api/v1/health` itself is verified passing in `test_step13_pipeline.py`.
3. **Synchronous HTTP execution for very large trajectories:** Full 70k–85k trajectories now load and process cleanly via API, though in browser usage they take ~1–2 min synchronously without a background job queue.
4. **Upload byte cap:** `POST /api/upload-gnss` remains capped at `50 MB`, safely fitting each standalone Seattle trajectory (`11.5–15.3 MB`) but rejecting the combined 4-trajectory CSV (`54.4 MB`).
5. **Exploratory models:** Predictions remain unverified prototype outputs from 60 human-verified Seattle road segments; `primary`/`secondary` fast-arterial `HIGHWAY` calls in tag-free `Set F` (`825` + `742` in Step 14) remain inherent kinematic ambiguity.
6. **Non-blocking test warnings:** `PytestConfigWarning` (`asyncio_mode` in `pyproject.toml`) and `StarletteDeprecationWarning` (`httpx` with `starlette.testclient`).
7. **Existing Step 13 DB (`gnss_app_local.db`):** Intentionally kept untouched for SHA-256 preservation; on its next live write startup, `_ensure_step15_columns()` will add the 4 Step 15 columns non-destructively.

---

## 5. Protected Artifact Integrity

All **20** protected files (frozen Step 12 bundles & manifest, original datasets, human labels, exploratory models, Step 11 & Step 14 reports, `step14_full_validation.db`, and `gnss_app_local.db`) passed exact 64-character SHA-256 verification inside `test_step15_reliability.py::test_all_protected_artifacts_unchanged` (full table recorded in [step15_test_results.md](step15_test_results.md)).
