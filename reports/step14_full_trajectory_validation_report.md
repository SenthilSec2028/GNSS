# Step 14 — Full-Trajectory Validation & Classification Audit

**Official Project Title:**  
DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD

**Project Root:** `E:\GNSS`  
**Status:** Step 14 complete — all **306,214** 10 Hz epochs (**30,625** 1 Hz anchors × 3 frozen models = **91,875** persisted predictions) processed with zero failures, zero duplicates, exact `0.00000000` feature parity against `amazon_gnss_features_v2.csv`, and unchanged SHA-256 checksums across all protected artifacts.

> **Important Evaluation Disclaimer:** All full-dataset predictions reported here are **unverified prototype outputs** from frozen Step 12 models trained on 60 human-verified Seattle segments (`39` HW, `21` SR). Cross-tabulations against OSM `highway` tags are **read-only tag-comparison audits**, **NOT** ground-truth accuracy.

---

## 1. Complete Dataset Coverage, Feature Parity & Data Integrity

The complete Amazon Precision GNSS Seattle dataset (`data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv`, `ref_*` columns excluded) was processed one full trajectory at a time through the exact Step 13 `IntegratedGNSSPipeline` into a separate validation database (`data/runtime/step14_full_validation.db`, `35.99 MB`).

| Trajectory | Input Epochs (10 Hz) | Valid Epochs | Dropped / Invalid | Dup Keys | Duration (s) | 1 Hz Anchors | Mean / P95 / Max EHPE (m) | Mean Speed (m/s) | v2 Max Abs Diff | v2 NaN Mismatches | Inf Features |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `trajectory_01` | 70,341 | 70,341 | 0 | 0 | 7,034.0 | 7,035 | 0.297 / 1.08 / 15.98 | 10.767 | `0.0` | 0 | 0 |
| `trajectory_02` | 85,561 | 85,561 | 0 | 0 | 8,556.0 | 8,557 | 0.466 / 2.14 / 23.17 | 9.375 | `0.0` | 0 | 0 |
| `trajectory_03` | 70,411 | 70,411 | 0 | 0 | 7,041.0 | 7,042 | 0.979 / 4.51 / 47.28 | 9.648 | `0.0` | 0 | 0 |
| `trajectory_04` | 79,901 | 79,901 | 0 | 0 | 7,990.0 | 7,991 | 2.923 / 20.82 / 65.53 | 8.624 | `0.0` | 0 | 0 |
| **Total** | **306,214** | **306,214** | **0** | **0** | **30,621.0** | **30,625** | — | — | **`0.0`** | **0** | **0** |

- **Temporal continuity audit:** Exact uniform `dt = 0.1000 s` across all 4 trajectories (`dt_gt_0.2 = 0`, `dt_le_0 = 0`, `week_jumps = 0`), zero out-of-range or non-finite lat/lon values, and zero nulls across all 11 required precision channels (`prec_lat_deg`, `prec_lon_deg`, `prec_alt_m`, `prec_sog_mps`, `prec_cog_deg`, `prec_vert_vel_mps`, `prec_pos_mode`, `prec_ehpe_m`, `prec_evpe_m`, `gps_week`, `gps_tow_sec`).
- **Validation DB integrity:** `gnss_trajectories = 4`, `gnss_processing_runs = 12`, `gnss_classification_points = 91,875`, `dup(run_id, epoch_idx) = 0`, `null predicted_class = 0`.
- **FastAPI endpoint check on `step14_full_validation.db`:** `GET /health`, `GET /api/models`, `GET /api/classification-summary` (`30,625` primary anchors, `4,564 → 2,767` switches), and `GET /api/results/trajectory_01..04?model_tier=primary` (`7,035` / `8,557` / `7,042` / `7,991` anchors with `631` / `707` / `571` / `593` GeoJSON OSM ways) all returned `200 OK`. Confirmed `POST /api/samples/load/trajectory_01?max_epochs=70341` returns `422` (intentional interactive web cap of `max_epochs <= 15,000`).

---

## 2. Investigation of Set F Zero-`HIGHWAY` Result (Step 13 `trajectory_01_s0_n2500`)

**Verdict: 100% legitimate non-highway driving slice — NOT a pipeline, feature, or threshold bug.**

1. **Zero motorway/ramp roads present in the slice:** In `trajectory_01` epochs `0..2500` (first 250 s, 251 anchors), every HMM-matched road was a surface street:
   - `secondary`: `187` anchors
   - `residential`: `44` anchors
   - `primary`: `20` anchors
   - `motorway` / `motorway_link`: **`0` anchors** (mean speed `8.859 m/s` ≈ 19.8 mph, max `15.23 m/s` ≈ 34.1 mph).
2. **All three frozen models agreed on `HIGHWAY = 0`:**
   - `Set F (primary)`: `URBAN_ARTERIAL_OR_COLLECTOR = 190`, `SERVICE_ROAD = 41`, `UNCERTAIN = 20`, max `P(HIGHWAY) = 0.4537` (mean `0.1027`, well below the `0.65` gate).
   - `Set G (secondary)`: `URBAN_ARTERIAL_OR_COLLECTOR = 207`, `SERVICE_ROAD = 41`, `UNCERTAIN = 3`, max `P(HIGHWAY) = 0.2023` (mean `0.0478`).
   - `Set A (baseline)`: `URBAN_ARTERIAL_OR_COLLECTOR = 187`, `SERVICE_ROAD = 41`, `UNCERTAIN = 23`, max `P(HIGHWAY) = 0.4195` (mean `0.1170`).
3. **Set F immediately detects highway once entered:** The first `motorway`/`motorway_link` anchor in `trajectory_01` occurs at **epoch `5390`** (~539 s), and `Set F` produces its first `HIGHWAY` prediction 2 seconds later at **epoch `5410`**. Over the full `trajectory_01` (`7,035` anchors), `Set F` predicts **`1,183` `HIGHWAY` anchors (`16.82%`)**.
4. **Why `UNCERTAIN` differed (`20` vs `3` vs `23`):** All `20` `Set F` abstentions in the slice were `insufficient_valid_features` — specifically `17` anchors with `11` low-speed heading-gated `NaN`s (`11/50 = 22.0% > 20%` threshold). Those exact same `11` `NaN`s are only `11/60 = 18.3% <= 20%` in `Set G`, so `Set G` scored them instead of abstaining!

---

## 3. Full-Dataset Model Comparison (`30,625` 1 Hz Anchors per Model)

| Model Tier | Feats | OSM Tags | `HIGHWAY` | `SERVICE_ROAD` | `URBAN_ARTERIAL` | `UNCERTAIN` (Abst.) | Unc: Missing Feats | Unc: Gate/Agree | `P(HW)` Mean / Med / P90 | `P(HW)` Max | Time (s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `Set A` (GNSS-Only) | 46 | No | 4,209 (13.7%) | 1,905 (6.2%) | 17,381 (56.8%) | 7,130 (**23.3%**) | 6,636 (93.1%) | 494 | 0.2896 / 0.1423 / 0.8418 | 0.9917 | 402.67 |
| `Set F` *(Primary)* | 50 | No | **4,533 (14.8%)** | 1,977 (6.5%) | 17,922 (58.5%) | 6,193 (**20.2%**) | 5,848 (94.4%) | 345 | 0.2836 / 0.1226 / 0.8632 | 0.9921 | 437.93 |
| `Set G` (OSM-Assisted) | 60 | Yes | 3,191 (10.4%) | 2,903 (9.5%) | 24,339 (79.5%) | 192 (**0.63%**) | 12 (6.3%) | 180 | 0.1638 / 0.0434 / 0.7815 | 0.9960 | 442.79 |

*See [step14_model_comparison.csv](step14_model_comparison.csv), [step14_classification_distribution.csv](step14_classification_distribution.csv), and [step14_classification_distribution.png](visualizations/step14_classification_distribution.png).*

### Pairwise Agreement Across Identical HMM Anchors (`30,625` Anchors)

| Pair | Agreeing Anchors | Share (%) |
|---|---:|---:|
| `Set F` vs `Set A` | 29,166 | 95.24% |
| `Set F` vs `Set G` | 22,812 | 74.49% |
| `Set A` vs `Set G` | 22,027 | 71.92% |
| All 3 models agree | 21,723 | 70.93% |

### Read-Only OSM `highway` Tag Comparison (NOT Ground-Truth Accuracy)

| Matched OSM Tag (`n`) | `Set F` `HIGHWAY` | `Set F` `SERVICE_ROAD` | `Set F` `URBAN_ART` | `Set F` `UNCERTAIN` | `Set G` `HIGHWAY` | `Set G` `SERVICE_ROAD` | `Set G` `URBAN_ART` | `Set G` `UNCERTAIN` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `motorway` (`2,325`) | 2,116 (91.0%) | 83 (3.6%) | 0 | 126 (5.4%) | 2,202 (94.7%) | 48 (2.1%) | 0 | 75 (3.2%) |
| `motorway_link` (`1,174`) | 850 (72.4%) | 92 (7.8%) | 0 | 232 (19.8%) | 981 (83.6%) | 128 (10.9%) | 0 | 65 (5.5%) |
| `primary` (`11,117`) | 825 (7.4%) | 83 (0.7%) | 8,388 (75.5%) | 1,821 (16.4%) | 8 (0.1%) | 120 (1.1%) | 10,968 (98.7%) | 21 (0.2%) |
| `secondary` (`10,653`) | 742 (7.0%) | 202 (1.9%) | 7,681 (72.1%) | 2,028 (19.0%) | 0 (0.0%) | 229 (2.1%) | 10,405 (97.7%) | 19 (0.2%) |
| `tertiary` (`3,011`) | 0 | 45 (1.5%) | 1,853 (61.5%) | 1,113 (37.0%) | 0 | 45 (1.5%) | 2,966 (98.5%) | 0 |
| `service` (`1,183`) | 0 | 816 (69.0%) | 0 | 367 (31.0%) | 0 | 1,183 (100.0%) | 0 | 0 |
| `residential` (`1,161`) | 0 | 655 (56.4%) | 0 | 506 (43.6%) | 0 | 1,149 (99.0%) | 0 | 12 (1.0%) |
| `primary_link` (`1`) | 0 | 1 (100.0%) | 0 | 0 | 0 | 1 (100.0%) | 0 | 0 |

### Key Analytical Findings

1. **Missing-feature denominator asymmetry (critical discovery):** **`94.4%` (`5,848 / 6,193`) of `Set F` abstentions and `93.1%` (`6,636 / 7,130`) of `Set A` abstentions** are caused by `MAX_MISSING_FRACTION = 0.20` firing when legitimate low-speed heading-gated GNSS features (`< 1.5 m/s` at stops) become `NaN` — NOT sensor failures and NOT ensemble disagreement (`345` in Set F, `494` in Set A, `180` in Set G). Because `Set G` adds 14 always-populated road/snap features, the exact same `10–11` `NaN`s fall below `20%` (`11/60 = 18.3%`), slashing abstentions from `20.2%` to `0.63%`.
2. **Tag-free `Set F` vs OSM-assisted `Set G` on fast arterials:** On `primary` and `secondary` roads, `Set F` flags `825 + 742 = 1,567` anchors as `HIGHWAY` (when `P(HW) >= 0.65`, which intentionally bypasses `is_urban_arterial_context`), whereas `Set G` flags only `8` (`0.04%`). Without human labels on those arterial stretches, we do **not** claim whether they are expressway-like arterials or false positives — they reflect the fundamental kinematic ambiguity that tag-free models face.
3. **`motorway_link` / `motorway` behavior:** Across `3,499` `motorway` + `motorway_link` anchors, mean `P(HIGHWAY)` is `0.8364` (Set F, `2,966` `HIGHWAY`), `0.8772` (Set G, `3,183` `HIGHWAY`), and `0.8096` (Set A, `2,809` `HIGHWAY`). Only `175`–`201` anchors were called `SERVICE_ROAD` (mostly slow/congested ramps or potential parallel-road map-match ambiguity).
4. **Residential-road semantic gap:** `is_urban_arterial_context` only covers `{"primary", "secondary", "tertiary"}`. Consequently, `residential` anchors (`n = 1,161`) are routed into `SERVICE_ROAD` (`655` in Set F, `1,149` in Set G) rather than a dedicated local/residential class — a taxonomy limitation to address in future work.

*See [step14_model_comparison.png](visualizations/step14_model_comparison.png).*

---

## 4. Full-Trajectory Map-Matching Evaluation (Nearest-Road vs. HMM Viterbi)

| Trajectory | Anchors / Trans | Unique Ways (Near → HMM) | Overrides (Near≠HMM) | Road-ID Switches (Near → HMM) | Road-ID Red. | Category Switches (Near → HMM) | Category Red. | Snap Mean (Near → HMM, m) | Snap P95 (Near → HMM, m) | HMM Conf Mean / `<0.5` | Non-Adj Jumps (Near → HMM) | Direct MW↔Local (Near → HMM) | Speed Spikes `>50 m/s` |
|---|---:|---|---:|---|---:|---|---:|---|---|---|---:|---:|---:|
| `trajectory_01` | 7,035 / 7,034 | 952 → 631 | 410 (5.8%) | 1,180 → 672 | **43.05%** | 575 → 31 | **94.61%** | 2.534 → 2.629 | 5.231 → 5.406 | 0.7630 / 1,293 | 79 → 29 | 25 → 0 | 0 |
| `trajectory_02` | 8,557 / 8,556 | 1,052 → 707 | 505 (5.9%) | 1,336 → 800 | **40.12%** | 640 → 70 | **89.06%** | 3.767 → 3.873 | 12.014 → 12.665 | 0.7289 / 1,754 | 96 → 51 | 28 → 3 | 0 |
| `trajectory_03` | 7,042 / 7,041 | 801 → 571 | 402 (5.7%) | 1,007 → 634 | **37.04%** | 437 → 48 | **89.02%** | 2.733 → 2.856 | 7.126 → 7.328 | 0.7485 / 1,272 | 75 → 31 | 21 → 1 | 0 |
| `trajectory_04` | 7,991 / 7,990 | 828 → 593 | 423 (5.3%) | 1,041 → 661 | **36.50%** | 447 → 55 | **87.70%** | 2.664 → 2.774 | 6.449 → 6.713 | 0.7447 / 1,554 | 80 → 35 | 15 → 3 | 2 |
| **ALL 4 POOLED** | **30,625 / 30,621** | 3,633 → 2,502 | **1,740 (5.68%)** | **4,564 → 2,767** | **39.37%** | **2,099 → 204** | **90.28%** | **2.958 → 3.067** | **6.949 → 7.129** | **0.7454 / 5,873** | **330 → 146** | **89 → 7** | **2** |

*See [step14_map_matching_evaluation.csv](step14_map_matching_evaluation.csv).*

- **Consistent full-scale stability gains:** HMM reduced road-ID switches by **36.5%–43.1%** (**39.37%** pooled), road-category switches by **87.7%–94.6%** (**90.28%** pooled), non-adjacent jumps (`>5 m` gap) by **55.76%** (`330 → 146`), and impossible direct `motorway ↔ residential/service` jumps by **92.13%** (`89 → 7`), with only a **+0.109 m** mean snap-distance trade-off (`+0.180 m` at P95).
- **Why pooled reduction (`39.37%`) differs from Step 13's 2,500-epoch slice (`58.76%`):** Early slices stayed mostly in low-speed corridors where jitter dominated; full drives traverse denser freeway interchanges and real turning sequences where legitimate road transitions are far more frequent.
- **Ambiguity hotspots:** `11,651` anchors (`38.04%`) have ambiguity margin `< 3.0 m` (parallel roads / dense grids), and `trajectory_02` has the largest max/P95 snap (`60.763 m` / `12.665 m`), while `trajectory_04` carries the highest GNSS error (`mean EHPE = 2.923 m`, `P95 = 20.82 m`, `max = 65.53 m`) and the only `2` implied speed spikes `> 50 m/s`.
- *(Metric note: `db_classification_summary` averages the 4 per-trajectory means unweighted (`2.925 → 3.033 m`), whereas `step14_map_matching_evaluation.csv` reports the exact anchor-weighted pooled mean (`2.958 → 3.067 m`).)*

---

## 5. Processing Performance & Resource Usage

- **Pipeline initialization:** `23.99 s` (SHA-256 verification of 3 bundles + 41,552 OSM ways + 192,418 directed segments + UTM topology/motorway indices).
- **Total Step 14 wall-clock runtime:** `1,640.26 s` (`27.3 min`) — includes full 306,214-row v2 parity audit, 12 complete `process_trajectory` calls (running HMM 3× per trajectory for exact Step 13 parity), transition geometry audits, SQLite inserts (`91,875` rows), and visualization export.
  - Model runtime totals (including per-call feature extraction & HMM): `Set A`: `402.67 s` (`13.15 s / 10k ep`), `Set F`: `437.93 s` (`14.30 s / 10k ep`), `Set G`: `442.79 s` (`14.46 s / 10k ep`).
- **Peak Python heap (`tracemalloc`):** `509.49 MB` (bounded by holding one full trajectory at a time + `gc.collect()`).
- **Validation DB size:** `35.99 MB` (`37,740,544` bytes).
- **Measurement note:** Windows `psapi.GetProcessMemoryInfo` via `ctypes` returned `-1.0 MB` (missing explicit `argtypes`/`restype` pointer declaration in the helper); Python heap was accurately captured via `tracemalloc`. No post-hoc fabrication was inserted.

---

## 6. Problems Discovered, Limitations & Recommendations

### Problems Discovered & Root Causes
1. **No bug in Step 13 `Set F` zero-highway slice:** Legitimate surface-street segment (`trajectory_01` epochs `0..2500`).
2. **Low-speed `NaN` abstention asymmetry (design limitation in Step 12 `predict_road_class.py`):** `MAX_MISSING_FRACTION = 0.20` conflates legitimate stopped/low-speed heading-gated `NaN`s with missing sensor data and penalizes compact feature sets (`46`/`50` feats) far more than `Set G` (`60` feats).
3. **Interactive API slice cap:** `POST /api/samples/load/{id}` caps `max_epochs <= 15,000` (returns `422` for full 70k–85k trajectories) and `POST /api/upload-gnss` caps uploads at `50 MB` (`amazon_gnss_all_trajectories.csv` is `57.1 MB`). Standalone full-trajectory runs should use batched/scripted ingestion or raise the cap intentionally with background job support.
4. **HMM recomputation overhead during 3-model comparison:** `compare_all_models=True` runs Viterbi HMM three separate times on identical inputs; caching the HMM result per `(trajectory_id, stride)` would cut multi-model latency by ~3×.
5. **Minor remaining limitations:** `residential` lacks a dedicated non-service class in `is_urban_arterial_context`; PostgreSQL 18 (`postgresql-x64-18`) still lacks configured credentials in `.env` (active runtime storage remains honest `sqlite_fallback`); `tracemalloc` overhead inflated Step 14 timing slightly; and `psapi` ctypes RSS returned `-1.0`.

### Recommendations (Without Altering Frozen Step 12 Models)
1. **Next modeling iteration (future step):** Separate *legitimate low-speed heading-gated NaNs* from *true missing sensor channels* in the abstention guard instead of applying a flat `20%` raw-NaN cutoff across unequal feature counts.
2. **Taxonomy improvement:** Add a `LOCAL_OR_RESIDENTIAL` context category or targeted human labels for `residential` and high-speed `primary`/`secondary` arterials before claiming general road-type precision.
3. **App performance optimization:** Reuse HMM matches across `compare_all_models=True` runs and add async job execution for full 70k–85k epoch trajectories.
4. **Production DB setup:** Configure `gnss_user` / `gnss_map_matching` and `E:\GNSS\.env` to move from `sqlite_fallback` to live PostgreSQL 18.
5. **Optional map-matching polish:** Inspect the `7` remaining direct `motorway ↔ residential/service` jumps (`trajectory_02`: 3, `trajectory_03`: 1, `trajectory_04`: 3) to test whether a ramp-connectivity penalty in the Viterbi transition matrix eliminates them cleanly.

---

## 7. Generated Artifacts & Integrity Verification

### Step 14 Files Created
- `scripts/step14_full_trajectory_validation.py` *(updated heatmap text contrast line `#f8fafc` / `#0f172a` for readability)*
- `data/runtime/step14_full_validation.db` (`35.99 MB`, 4 trajectories, 12 runs, 91,875 anchor rows)
- `reports/step14_full_trajectory_validation_report.md` *(this report)*
- `reports/step14_model_comparison.csv`
- `reports/step14_trajectory_summary.csv`
- `reports/step14_classification_distribution.csv`
- `reports/step14_map_matching_evaluation.csv`
- `reports/step14_audit_metrics.json`
- `reports/visualizations/step14_classification_distribution.png`
- `reports/visualizations/step14_model_comparison.png`

### SHA-256 Integrity Checksums (All Unchanged: `protected_hashes_unchanged = true`, `step13_db_unchanged = true`)

| Protected Artifact | SHA-256 |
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
| `data/runtime/gnss_app_local.db` *(Step 13 DB)* | `841d2129664dd179827409a744dd3b5de93ddd3eff4fab7193ca4e26edce8867` |
