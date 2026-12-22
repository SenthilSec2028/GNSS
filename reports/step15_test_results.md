# Step 15 — Test Results & Integrity Verification

**Official Project Title:**  
DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD

**Executed:** 2026-12-21  
**Environment:** `E:\GNSS\.venv` (Python `3.12.10`, `pytest 9.2.0`, `fastapi 0.168.3`, `scikit-learn 1.10.0`)

---

## 1. Test Suite Summary

| Suite | Command | Result | Notes |
|---|---|---|---|
| Step 13 + Step 15 Integration & Reliability | `.\.venv\Scripts\python.exe -m pytest backend/tests/test_step13_pipeline.py backend/tests/test_step15_reliability.py -v -s` | **`14 passed, 2 warnings in 65.38s`** | Executed outside Windows sandbox (`asyncio.run` loopback restriction); isolated `tmp_path` SQLite DBs used so Step 13/14 DBs were untouched. |
| Pre-existing scaffold stub | `.\.venv\Scripts\python.exe -m pytest backend/tests/test_health.py -v` | **`1 setup ERROR`** *(pre-existing)* | Uses `@pytest.mark.asyncio` / async `client` fixture from `conftest.py`, but `pytest-asyncio` is not installed (`plugins: anyio-4.16.0` only). Not modified in Step 15. `GET /api/v1/health` itself **passed** inside `test_step13_pipeline.py::test_health_and_legacy_health`. |

### Detailed Test Outcomes (`14 / 14` Active Tests Passed)

| File | Test Name | Status | What Was Verified |
|---|---|---|---|
| `test_step13_pipeline.py` | `test_health_and_legacy_health` | PASS | `/health` and `/api/v1/health` return `200`, 3 verified models, 41,552 OSM ways, manifest prefix `f79bc9ae7493a044`. |
| `test_step13_pipeline.py` | `test_models_catalog_and_exact_feature_counts` | PASS | `Set A` = 46, `Set F` = 50 (default), `Set G` = 60. |
| `test_step13_pipeline.py` | `test_dashboard_html_served` | PASS | Dark-themed dashboard served at `GET /` with required labels/legend. |
| `test_step13_pipeline.py` | `test_samples_list` | PASS | Lists `trajectory_01..04` totaling `306,214` 10 Hz epochs. |
| `test_step13_pipeline.py` | `test_api_error_handling` | PASS | `404` unknown ID/sample, `422` invalid tier, `400` empty/missing-coord/bad-lat/short-JSON/short-process (`< 60` epochs). |
| `test_step13_pipeline.py` | `test_feature_parity_against_v2_and_schema_completeness` | PASS | Exact `NaN` mask and `< 1e-4` diff on all 33 base v2 features; zero infinities; complete Set A/F/G schemas. |
| `test_step13_pipeline.py` | `test_end_to_end_compare_reproducibility_and_summary` | PASS | Exact `0.0` probability diff on rerun, valid GeoJSON overlays, CSV upload round-trip, `raw_ml_class` strictly in 4 Step 12 classes, `predicted_class` in 6 display classes, DB summary isolates primary runs. |
| `test_step13_pipeline.py` | `test_protected_files_unchanged` | PASS | All 10 Step 13 tracked protected prefixes match baseline. |
| `test_step15_reliability.py` | `test_residential_and_other_road_taxonomy_unit` | PASS | `residential`/`living_street` → `LOCAL_STREET`; `primary_link`/`unclassified` → `OTHER_ROAD`; `service` stays `SERVICE_ROAD`; `UNCERTAIN`/`unexpected_missing`/`startup_incomplete` never hidden. |
| `test_step15_reliability.py` | `test_low_speed_gated_vs_sensor_dropout_and_residential_real_data` | PASS | Legacy `20` `insufficient_valid_features` → Step 15 kept `3` `startup_incomplete` as `UNCERTAIN` and scored `>= 17` post-startup `low_speed_gated` anchors (`unexpected_missing=0`, confidence capped `<= "medium"`); zero `residential` displayed as `SERVICE_ROAD` (`raw_ml_class` preserved); injected moving `prec_cog_deg=NaN` **still caught as `unexpected_missing` → `UNCERTAIN`**. |
| `test_step15_reliability.py` | `test_large_trajectory_chunked_load_and_safety_limits` | PASS | `20,000`-epoch chunked load (`> 15,000` old cap) stored as `disk_csv`, returned `2,001` exact ordered 1 Hz anchors (`0..19999`), DB preview `<= 1,200` pts, `hmm_runs_executed == 1`, `max_epochs=100001` returns `422`, and `100,001`-row DataFrame rejected by `parse_and_validate_gnss_df`. |
| `test_step15_reliability.py` | `test_compare_all_models_reuses_single_hmm` | PASS | Monkeypatched `run_viterbi_on_stream` call count == **`1`** during `compare_all_models=True`; identical `context_digest` across `primary`, `secondary`, and `baseline`. |
| `test_step15_reliability.py` | `test_step15_dashboard_and_models_metadata` | PASS | `/api/models` reports `LOCAL_STREET`, `OTHER_ROAD`, `step15_physical_gate_provenance`, `max_sample_epochs=100000`; `GET /` contains all Step 15 UI labels/limits. |
| `test_step15_reliability.py` | `test_all_protected_artifacts_unchanged` | PASS | Full 64-character SHA-256 verification across all 20 protected artifacts passed verbatim. |

### Warnings (Non-Blocking)
1. `PytestConfigWarning: Unknown config option: asyncio_mode` (pre-existing in `pyproject.toml`).
2. `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated`.
3. `PytestUnknownMarkWarning: Unknown pytest.mark.asyncio` (only in pre-existing `backend/tests/test_health.py`).

---

## 2. Benchmark & Full-Dataset Validation (`benchmark_step15.py`)

- **Command exit:** `0` (`task-1788`)
- **`2,500`-epoch compare benchmark:** `4.77 s` (3× legacy) → **`1.80 s`** (1× shared) — **`2.65×` faster (`-62.2%`)**
- **`10,000`-epoch compare benchmark:** `16.70 s` (3× legacy) → **`6.49 s`** (1× shared) — **`2.57×` faster (`-61.1%`)**
- **All 4 full trajectories (`306,214` epochs / `30,625` 1 Hz anchors):**
  - Chunked load times: `0.59 s` (`t1`), `0.63 s` (`t2`), `0.67 s` (`t3`), `0.74 s` (`t4`)
  - Step 15 shared context: `522.27 s`; inference across all 3 models: `114.00 s`; combined **`636.27 s`** (vs `1,283.39 s` Step 14 model calls)
  - Peak Python heap (`tracemalloc`): **`109.96 MB`** (vs `509.49 MB` in Step 14)
  - Missingness accounting across all 3 tiers: `complete=21,143`, `low_speed_gated=9,442` (`9,442` capped `<= "medium"`), `startup_partial=28`, `startup_incomplete=12`, `unexpected_missing=0`
  - `HIGHWAY` counts unchanged across all 3 models: `Set A=4,209`, `Set F=4,533`, `Set G=3,191`

---

## 3. PostgreSQL Live Connectivity Check

- Checked via `psycopg.connect` against `127.0.0.1:5432` (outside sandbox):
  - `.env` exists: `False`
  - `POSTGRES_*` / `PG*` env vars set: `[]`
  - Result: `OperationalError: FATAL: password authentication failed for user "gnss_user"`
- Fallback behavior preserved: `sqlite_fallback` (`data/runtime/gnss_app_local.db`). Live authenticated PostgreSQL execution remains **untested** until the user creates `gnss_user`/`gnss_map_matching` and populates `E:\GNSS\.env`.

---

## 4. Protected Artifact SHA-256 Checksums (All 20 Verified Unchanged)

| Path | SHA-256 |
|---|---|
| `data/labels/seattle/seattle_human_review_decisions_v1.csv` | `e96bcb567461ed62e170830716b15414b1013afc2fd37003b80e9953aa872806` |
| `data/processed/amazon_gnss/human_verified_ml_features.csv` | `7ebdf2fb9dfcd582c99cda8704ebf2edd49c61640937b3070a69b27271a89f59` |
| `data/processed/amazon_gnss/amazon_gnss_features_v2.csv` | `99eb510ff2d0371248aece2e3f137a73bda413463b20a50346f41d2f9f3813c5` |
| `data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv` | `57a299a339bfc59d5bab5c84e03bf953c08d7d5341b76894d19a6a4332d8e0db` |
| `data/labels/seattle/seattle_roads_labeled_v2.geojson` | `570849533c7bdedf1157bfa39b12ddfbe2c3fea11ef8358c639f43d04be7c200` |
| `data/labels/seattle/seattle_advanced_predictions_v1.csv` | `38ba4793cf1ab434d6e57f0290dae9f0f6705f94c5d84cb5b022cdca2479414b` |
| `ml/models/seattle_exploratory_logreg_v1.joblib` | `3cbb60904c297370026ab3d74c67a2d632f138dcbff9bab4e6355e5f388fed5a` |
| `ml/models/seattle_exploratory_rf_v1.joblib` | `6fb2dc2fce6c2cb85f6993e9b04837c736ea1164845d1e55d590f58b3df43d92` |
| `ml/models/seattle_final_gnss_only_set_a_v1.joblib` | `f2da21092cb18869836da267ad3b5d667865b3d70b999c5e952ee307f3fe144b` |
| `ml/models/seattle_final_tag_free_multi_set_f_v1.joblib` | `b02b3dbd67151aa0cdaec1476ada0238f095345530972748564a4a8dd2e0300a` |
| `ml/models/seattle_final_osm_assisted_set_g_v1.joblib` | `d135abf6a75ee9883e790d3cd98ae07398a9223a2b7fa90e085149e40529d210` |
| `ml/models/seattle_final_models_manifest_v1.json` | `f79bc9ae7493a04469259c5f71ae2b15d6b0e602e098f896924ddabe9c5b995a` |
| `reports/step11_independent_validation_report.md` | `e80e21937d49989b4852539bc505d34250abee7933f3f48c4da16819b44ac003` |
| `reports/step14_full_trajectory_validation_report.md` | `2d0b2aebffbb07dabd1284fcb0acfea69726010fba9ca758e8aab30094a782bb` |
| `reports/step14_model_comparison.csv` | `b07b488afcc4b6f69b3a938d8eb3bc8fb3cc13abfac48a2fb1b08042c9c91153` |
| `reports/step14_trajectory_summary.csv` | `f1a61f66b460e9f60471ad8f9fd6eb72614ff8423cb7a69ea0333c75e1856aa7` |
| `reports/step14_classification_distribution.csv` | `d5551b2b201bce9f1b8d3d47dcac8dfcef8373eaea0e46930056cbf72ba912ab` |
| `reports/step14_map_matching_evaluation.csv` | `4eb13fcfb7da4b37d41255390f1d0c75e9abcf27d85fb88c3f9c13f00b5b5ffc` |
| `data/runtime/step14_full_validation.db` | `c2daa68130db29a41b09caad4973a8fcb6aa45289316bc0d89a5e8886717a40d` |
| `data/runtime/gnss_app_local.db` | `841d2129664dd179827409a744dd3b5de93ddd3eff4fab7193ca4e26edce8867` |
