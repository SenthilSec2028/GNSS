# Step 13 — End-to-End GNSS Map-Matching and AI Classification Application

**Official Project Title:**  
DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD

**Project Root:** `E:\GNSS`  
**Status:** Step 13 complete (application integrated, tested, and verified on frozen Step 12 models; **PostgreSQL 18 service running but awaiting configured user credentials in `.env` — active runtime storage honestly reports `sqlite_fallback`**).

---

## 1. Architecture & Reused Project Components

Rather than duplicating ML logic or building a simplified demo, the FastAPI backend (`backend/app/main.py`) integrates the exact verified modules from Steps 1–12 inside a thread-safe singleton (`IntegratedGNSSPipeline`):

| Pipeline Stage | Module / Reused Component | Behavior |
|---|---|---|
| 1. GNSS Data Input | `POST /api/upload-gnss`, `POST /api/samples/load/{trajectory_id}` | Accepts Amazon-standardized CSV, generic `lat/lon/timestamp` CSV/JSON (up to 50 MB), or 1-click slices from `amazon_gnss_all_trajectories.csv`. |
| 2. Validation & Preprocessing | `IntegratedGNSSPipeline.parse_and_validate_gnss_df` | Enforces WGS-84 bounds (`[-90, 90]`, `[-180, 180]`), finite coordinates/timestamps, strict monotonic deduplication, and preserves genuine `NaN` (never fabricates values). |
| 3. GNSS Error & Feature Extraction | `scripts/build_seattle_gnss_features_v2.py` (`compute_trajectory_features`) + `scripts/advanced_gnss_classification_optimization.py` | Computes exact 33 causal base v2 features + 3 causal `[t-10s, t]` distribution stats + 10 derived kinematic ratios (**46 Set A features**). Requires `>= 60` ordered 10 Hz epochs and non-null `prec_pos_mode` (returns HTTP `400` otherwise). |
| 4. OSM Road-Network Retrieval | `data/labels/seattle/seattle_roads_labeled_v2.geojson` | Loads 41,552 Seattle OSM ways once at startup, builds `STRtree` spatial indices, UTM (`EPSG:32610`) endpoint adjacency graph, and motorway proximity index. |
| 5. HMM Map Matching | `scripts/run_seattle_map_matching.py` (`build_directed_road_segments`, `run_viterbi_on_stream`) | Builds 192,418 directed segments, runs Viterbi sequence matching alongside nearest-road baseline ("Before HMM") at the selected anchor cadence (`stride=10` nominal 1 Hz). |
| 6. Road Geometry & Topology Features | `IntegratedGNSSPipeline._compute_road_network_features_for_id` (matching `advanced_gnss_classification_optimization.py` verbatim) | Computes `road_length_m`, `way_sinuosity`, endpoint neighbor counts/fractions, `junction_density_per_100m`, motorway proximity/parallelism, and HMM `prec_snap_dist_m`/`prec_conf_score`. |
| 7. Frozen Step 12 ML Inference | `scripts/predict_road_class.py` (`load_verified_bundle`, `predict_dataframe`) | SHA-256 verifies all 3 frozen bundles against `seattle_final_models_manifest_v1.json` (`f79bc9ae7493a044…`) at startup; zero retraining or mutation. |
| 8. Confidence & Abstention | Frozen bundle `conservative_policy` + urban arterial separator | Emits `HIGHWAY`, `SERVICE_ROAD`, `URBAN_ARTERIAL_OR_COLLECTOR`, or `UNCERTAIN` (`min_agreement=4`, `prob_highway_min=0.65`, `prob_service_max=0.35`). |

### Key New / Updated Application Files

- `backend/app/config.py` — Unified configuration (`PROJECT_ROOT`, `SYNC_POSTGRES_URL` via `psycopg3`, `DEFAULT_MODEL_TIER="primary"`, explicit `ALLOW_SQLITE_FALLBACK=True`).
- `backend/sql/postgres_schema.sql` — Standard PostgreSQL 18 DDL (`gnss_trajectories`, `gnss_processing_runs`, `gnss_classification_points`, no mandatory PostGIS extension required).
- `backend/app/core/storage.py` — PostgreSQL-first SQLAlchemy 2.0 repository with transparent SQLite fallback (`data/runtime/gnss_app_local.db`) and accurate per-tier summary aggregation.
- `backend/app/services/pipeline_service.py` — Full 8-stage `IntegratedGNSSPipeline` reusing existing project modules directly.
- `backend/app/main.py` — FastAPI server wiring lifespan initialization, all 6 required endpoints, auxiliary sample/trajectory endpoints, legacy `/api/v1/health`, and `GET /` dashboard serving.
- `backend/app/static/index.html` — Dark-themed interactive Leaflet + HTML5 Canvas single-page dashboard (52,452 bytes).
- `backend/tests/test_step13_pipeline.py` — Automated end-to-end verification suite (8 tests).

Existing project files, datasets, human labels, exploratory models, Step 10/11 artifacts, frozen Step 12 bundles/manifest, and the untouched React scaffold (`frontend/`) were preserved unchanged.

---

## 2. Feature-Schema Compatibility (Set A / Set F / Set G)

All three frozen Step 12 models were verified byte-for-byte against `ml/models/seattle_final_models_manifest_v1.json` and tested for exact schema completeness:

| Model Tier | Name | Features | Uses OSM `highway` Tags | Conservative Policy | Bundle SHA-256 (prefix) |
|---|---|---:|---|---|---|
| `primary` *(default)* | Tag-Free Multi (Set F) | **50** | No | agree ≥ 4, `P(HW) ≥ 0.65` / `≤ 0.35` | `b02b3dbd67151aa0` |
| `secondary` | OSM-Assisted Multi (Set G) | **60** | Yes | agree ≥ 4, `P(HW) ≥ 0.65` / `≤ 0.35` | `d135abf6a75ee988` |
| `baseline` | GNSS-Only (Set A) | **46** | No | agree ≥ 4, `P(HW) ≥ 0.65` / `≤ 0.35` | `f2da21092cb18869` |

- **Exact v2 numerical parity:** All 33 base causal GNSS features computed live on `trajectory_01` (first 1,200 epochs) matched `data/processed/amazon_gnss/amazon_gnss_features_v2.csv` with identical `NaN` startup masks and `max |diff| < 1e-4` (with zero infinities).
- **No silent fabrication:** Missing optional channels stay `NaN`, infinite values raise HTTP `400`, missing `prec_pos_mode` or `< 60` epochs return explicit HTTP `400` errors on processing, and invalid/low-agreement epochs emit `UNCERTAIN`.
- **Urban arterial separation:** `osm_highway` + motorway proximity/parallelism are passed into `predict_dataframe` strictly for separating `URBAN_ARTERIAL_OR_COLLECTOR` from `SERVICE_ROAD` (not as ML features in Set A or Set F).

---

## 3. FastAPI Endpoints

| Method | Path | Purpose | Error Handling |
|---|---|---|---|
| `GET` | `/health` | Service health, frozen model count, manifest SHA-256, OSM way count, active DB backend & `postgresql_connected` status | — |
| `GET` | `/api/models` | Full model catalog (`primary` default, `secondary`, `baseline`), exact feature lists, validation metrics, and `conservative_policy` | — |
| `POST` | `/api/upload-gnss` | Upload GNSS trajectory as `multipart/form-data` CSV (`file`) or JSON (`points` array); validates and stores in DB | `400` empty, oversized (>50 MB), corrupt CSV, missing coords/timestamps, out-of-range lat/lon, infinities, `< 12` rows; warns if `< 60` epochs or missing `prec_pos_mode` |
| `POST` | `/api/process-trajectory` | Runs full 8-stage pipeline (`model_tier`, optional `compare_all_models`, `stride`), persists run & anchor rows, returns GeoJSON overlays | `404` unknown `trajectory_id`, `422` invalid `model_tier`/`stride`, `400` unprocessable trajectory |
| `GET` | `/api/results/{trajectory_id}` | Returns latest stored run (optional `?model_tier=`), per-tier run map, classified anchors, decimated raw points, and matched OSM GeoJSON | `404` unknown `trajectory_id`, `422` invalid `model_tier` |
| `GET` | `/api/classification-summary` | DB-wide KPI summary across stored trajectories; primary totals aggregate **only** latest `primary` (Set F) runs | — |
| `GET` | `/` | Serves the dark-themed interactive dashboard (`backend/app/static/index.html`) | — |
| `GET` | `/api/samples` | Lists `trajectory_01..04` metadata (306,214 total 10 Hz epochs) | — |
| `POST` | `/api/samples/load/{trajectory_id}` | Loads a slice (`start_epoch`, `max_epochs`) from `amazon_gnss_all_trajectories.csv` into DB | `404` unknown sample |
| `GET` | `/api/trajectories` | Lists all loaded/uploaded trajectories in DB | — |
| `GET` | `/api/v1/health` | Backward-compatible legacy health endpoint | — |

Interactive OpenAPI docs are available at `/docs` and `/redoc`.

---

## 4. Dark-Themed Interactive Dashboard

Served directly from FastAPI at `GET /` (no separate Node build step required):

- **Header Status Strip:** Live badges for `3/3 Frozen Models SHA-256 OK`, active DB engine (`PostgreSQL 18` vs `sqlite_fallback` warning badge with hover tooltip), and `OSM: 41,552 ways`.
- **Consistent Color Palette & Legend:**
  - `#38bdf8` — `HIGHWAY`
  - `#34d399` — `SERVICE_ROAD`
  - `#a78bfa` — `URBAN_ARTERIAL_OR_COLLECTOR`
  - `#fbbf24` — `UNCERTAIN` (conservative abstention)
  - `#f43f5e` (dashed) — Raw GNSS trajectory (pre-match)
  - `#94a3b8` (dotted ring + white anchor border) — Nearest-road ≠ HMM override indicator
- **Interactive Controls:** 1-click Seattle sample loader (`trajectory_01..04` + slice selector), CSV upload form, stored trajectory switcher, model tier selector (**Tag-Free Multi (Set F)** default), HMM stride selector, **Process Trajectory** and **Compare All 3 Models** buttons, layer checkboxes, and **Dark Map / Satellite** basemap toggle.
- **KPI Strip:** Active model & anchor count, HW / SR / Art / Unc counts, Road Switches (`Nearest → HMM` and `%` reduction), Mean Snap Distance (`Nearest → HMM`), Mean / P95 GNSS `EHPE`, Mean HMM Confidence & override count.
- **Analytics Panels:** Pure HTML5 Canvas profile chart (`P(HIGHWAY)` with dynamic policy threshold lines from `/api/models`, `EHPE & Snap (m)`, `Speed (m/s)` with hover tooltip), **3-Model Comparison** table, **Before vs After HMM** breakdown, live **DB Summary**, and clickable **Anchors** table (pans & opens map popup).
- **Research Prototype Disclaimer:** Prominently displayed inside the sidebar stating that predictions are exploratory outputs from 60 human-verified training segments, not production ground truth.

---

## 5. Verification & Live Testing Results

### 5.1 Automated Test Suite (`pytest`)

Command: `.\.venv\Scripts\python.exe -m pytest backend/tests/test_step13_pipeline.py -v -s`  
Result: **`8 passed, 2 warnings in 12.63s`** (isolated temp SQLite test DB via `GNSS_TEST_SQLITE_PATH`).

*(Note: Python `asyncio.run()` stalls inside the Windows tool sandbox due to loopback `socketpair` restriction; pytest and the live uvicorn probe were executed cleanly outside the sandbox.)*

Verified checks:
1. `test_health_and_legacy_health` — `/health` and `/api/v1/health` return `200`, 3 models, 41,552 OSM ways, manifest prefix `f79bc9ae7493a044`.
2. `test_models_catalog_and_exact_feature_counts` — `primary` default = 50 (tag-free), `secondary` = 60 (OSM-assisted), `baseline` = 46 (GNSS-only).
3. `test_dashboard_html_served` — `GET /` serves full dark-themed dashboard containing required labels and comparison controls.
4. `test_samples_list` — All 4 Seattle trajectories present, summing to `306,214` 10 Hz epochs.
5. `test_api_error_handling` — `404` (unknown ID/sample), `422` (invalid `model_tier`), `400` (empty CSV, missing coords, out-of-range lat `95.0`, short JSON `< 12` rows, short `< 60`-row process).
6. `test_feature_parity_against_v2_and_schema_completeness` — Exact `NaN` mask and `< 1e-4` parity on all 33 base v2 features vs `amazon_gnss_features_v2.csv`, zero infinities, complete Set A/F/G schemas.
7. `test_end_to_end_compare_reproducibility_and_summary` — Exact **`0.0` probability difference** across repeated full pipeline runs (`matched_osm_id`, `predicted_class`, `model_agreement_count` identical), valid GeoJSON overlays, real `trajectory_03` CSV upload round-trip, and DB summary isolating `primary` totals.
8. `test_protected_files_unchanged` — All 10 tracked protected files matched baseline SHA-256 prefixes.

Warnings (non-blocking, dependency notices):
- `PytestConfigWarning: Unknown config option: asyncio_mode` (pre-existing setting in `pyproject.toml`).
- `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated`.

### 5.2 Live `uvicorn` End-to-End Probe (`127.0.0.1:18013`)

Executed live against the real `AppRepository` (no test override) and seeded `data/runtime/gnss_app_local.db` with 2,500-epoch (250 s, 251 1 Hz anchors each) slices of all 4 Amazon Precision GNSS trajectories:

- **Startup time:** `11.66 s`
- **Active DB reported by `/health`:** `storage_backend: "sqlite_fallback"`, `postgresql_connected: false` (due to `OperationalError` — placeholder password in `.env.example` / no `.env` configured)
- **Dashboard payload:** `52,452` bytes served at `GET /`

| Trajectory Slice (2,500 ep, 251 anchors) | Nearest Switches | HMM Switches | Switch Reduction | Overrides (Near≠HMM) | Mean EHPE (m) | Mean Snap (Near → HMM, m) | Mean HMM Conf | Primary (Set F) `HW / SR / ART / UNC` |
|---|---:|---:|---:|---:|---:|---|---:|---|
| `trajectory_01_s0_n2500` | 50 | 11 | **78.00%** | 22 | 0.179 | 2.633 → 2.818 | 0.6551 | `0 / 41 / 190 / 20` |
| `trajectory_02_s0_n2500` | 50 | 26 | **48.00%** | 17 | 0.113 | 2.034 → 2.159 | 0.7509 | `68 / 12 / 147 / 24` |
| `trajectory_03_s0_n2500` | 44 | 17 | **61.36%** | 19 | 0.090 | 1.538 → 1.612 | 0.7320 | `33 / 11 / 172 / 35` |
| `trajectory_04_s0_n2500` | 33 | 19 | **42.42%** | 14 | 0.097 | 1.695 → 1.761 | 0.7450 | `28 / 13 / 171 / 39` |
| **Combined Primary Summary (`1,004` anchors)** | **177** | **73** | **58.76%** | **72** | **0.120** | **1.975 → 2.087** | **0.7208** | **`129 / 77 / 680 / 118`** |

**3-Model Comparison on `trajectory_01_s0_n2500` (`251` anchors, identical HMM match):**

| Tier | Model | Feats | OSM Tags | `HIGHWAY` | `SERVICE_ROAD` | `URBAN_ARTERIAL_OR_COLLECTOR` | `UNCERTAIN` |
|---|---|---:|---|---:|---:|---:|---:|
| `primary` *(default)* | Tag-Free Multi (Set F) | 50 | No | 0 | 41 | 190 | 20 |
| `secondary` | OSM-Assisted Multi (Set G) | 60 | Yes | 0 | 41 | 207 | 3 |
| `baseline` | GNSS-Only (Set A) | 46 | No | 0 | 41 | 187 | 23 |

*(HMM reduces switching jitter consistently across all 4 trajectories — 58.76% fewer switches overall — with only a small +0.11 m average snap-distance trade-off. As expected, Set G abstains less than tag-free Set F and GNSS-only Set A because it incorporates OSM connectivity/proximity and HMM snap/confidence features. All predictions are exploratory prototype outputs and not verified ground truth.)*

---

## 6. Database Status & Limitations

1. **PostgreSQL 18 credentials not configured yet (honest status):** The Windows service `postgresql-x64-18` is installed and running on `127.0.0.1:5432`, but no `.env` file exists and the `.env.example` placeholder credentials fail with `FATAL: password authentication failed for user "gnss_user"`. The backend therefore runs transparently on `data/runtime/gnss_app_local.db` (`sqlite_fallback`). Live PostgreSQL persistence has **not** been tested against an authenticated database yet.
2. **Small exploratory training sample:** Frozen Step 12 models were trained on 60 human-verified Seattle road segments (`39` HW, `21` SR); real-world generalization beyond Seattle corridors is unproven.
3. **Strict 10 Hz / `prec_pos_mode` requirement:** Reusing `build_seattle_gnss_features_v2.py` verbatim guarantees zero train/serve skew, so uploaded trajectories must contain `>= 60` monotonic 10 Hz epochs and non-null `prec_pos_mode` (otherwise HTTP `400` is returned rather than fabricating values).
4. **Online basemap tiles:** Leaflet JS/CSS, CartoDB Dark Matter, and Esri World Imagery tiles require internet access when opened in a browser; the backend API and frozen inference run completely offline.
5. **Pre-existing React scaffold untouched:** `frontend/node_modules` is not installed; the Step 13 interactive dashboard is served directly by FastAPI at `GET /`.

---

## 7. Startup Instructions

### Run Immediately (Local SQLite Fallback — Pre-seeded with `trajectory_01..04`)

From `E:\GNSS` in PowerShell:

```powershell
$env:PYTHONPATH = "E:\GNSS\backend"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open:
- **Interactive Dashboard:** http://127.0.0.1:8000/
- **OpenAPI Docs:** http://127.0.0.1:8000/docs
- **Health Check:** http://127.0.0.1:8000/health

### Optional: Switch to Live PostgreSQL 18

1. Run in `psql` as your PostgreSQL superuser (`postgres`):
   ```sql
   CREATE USER gnss_user WITH PASSWORD '<your_strong_password>';
   CREATE DATABASE gnss_map_matching OWNER gnss_user;
   ```
2. Optionally apply `backend/sql/postgres_schema.sql` to `gnss_map_matching` (SQLAlchemy also auto-creates the tables on startup).
3. Create `E:\GNSS\.env` with:
   ```dotenv
   POSTGRES_USER=gnss_user
   POSTGRES_PASSWORD=<your_strong_password>
   POSTGRES_DB=gnss_map_matching
   POSTGRES_HOST=127.0.0.1
   POSTGRES_PORT=5432
   ```
4. Restart `uvicorn`; `GET /health` will automatically switch to `postgresql_connected: true` and `storage_backend: "postgresql"`.

### Re-run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests/test_step13_pipeline.py -v
```

---

## 8. Integrity Checksums (Unchanged Protected Artifacts)

| Path | Bytes | SHA-256 |
|---|---:|---|
| `data/labels/seattle/seattle_human_review_decisions_v1.csv` | 146,247 | `e96bcb567461ed62e170830716b15414b1013afc2fd37003b80e9953aa872806` |
| `data/processed/amazon_gnss/human_verified_ml_features.csv` | 18,304 | `7ebdf2fb9dfcd582c99cda8704ebf2edd49c61640937b3070a69b27271a89f59` |
| `data/processed/amazon_gnss/amazon_gnss_features_v2.csv` | 72,437,144 | `99eb510ff2d0371248aece2e3f137a73bda413463b20a50346f41d2f9f3813c5` |
| `data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv` | 57,088,938 | `57a299a339bfc59d5bab5c84e03bf953c08d7d5341b76894d19a6a4332d8e0db` |
| `data/labels/seattle/seattle_roads_labeled_v2.geojson` | 34,512,979 | `570849533c7bdedf1157bfa39b12ddfbe2c3fea11ef8358c639f43d04be7c200` |
| `data/labels/seattle/seattle_advanced_predictions_v1.csv` | 121,194 | `38ba4793cf1ab434d6e57f0290dae9f0f6705f94c5d84cb5b022cdca2479414b` |
| `ml/models/seattle_exploratory_logreg_v1.joblib` | 3,818 | `3cbb60904c297370026ab3d74c67a2d632f138dcbff9bab4e6355e5f388fed5a` |
| `ml/models/seattle_exploratory_rf_v1.joblib` | 731,819 | `6fb2dc2fce6c2cb85f6993e9b04837c736ea1164845d1e55d590f58b3df43d92` |
| `ml/models/seattle_final_gnss_only_set_a_v1.joblib` | 359,649 | `f2da21092cb18869836da267ad3b5d667865b3d70b999c5e952ee307f3fe144b` |
| `ml/models/seattle_final_tag_free_multi_set_f_v1.joblib` | 360,490 | `b02b3dbd67151aa0cdaec1476ada0238f095345530972748564a4a8dd2e0300a` |
| `ml/models/seattle_final_osm_assisted_set_g_v1.joblib` | 328,524 | `d135abf6a75ee9883e790d3cd98ae07398a9223a2b7fa90e085149e40529d210` |
| `ml/models/seattle_final_models_manifest_v1.json` | 23,641 | `f79bc9ae7493a04469259c5f71ae2b15d6b0e602e098f896924ddabe9c5b995a` |
| `reports/step11_independent_validation_report.md` | 14,931 | `e80e21937d49989b4852539bc505d34250abee7933f3f48c4da16819b44ac003` |
