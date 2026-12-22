# Seattle Human-Verified Binary Classification Dataset Quality Report

**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Generated:** 2026-12-19 19:07:46 UTC  
**Source Human Decisions CSV (Unmodified):** `data/labels/seattle/seattle_human_review_decisions_v1.csv` (SHA-256: `e96bcb567461ed62...`, `120` rows)  
**Source GNSS Feature CSV (Unmodified):** `data/processed/amazon_gnss/amazon_gnss_features_v2.csv` (`33` GNSS-only features)  
**Output 1 (Integrated Binary Dataset):** `data/processed/amazon_gnss/human_verified_binary_dataset.csv` (`60` rows × `52` cols)  
**Output 2 (ML Feature Matrix + Group Keys):** `data/processed/amazon_gnss/human_verified_ml_features.csv` (`60` rows × `41` cols)  

> [!CAUTION]
> **Small-Sample Generalization Warning:** With **`60` total verified samples** (`39` `highway`, `21` `service_road`), this dataset is a clean human-verified binary benchmark **not yet sufficient for reliable standalone model generalization** across unseen Seattle roads or cities. No classifier was trained in this preparation step.

---

## 1. Candidate Counts, Filtering & Binary Encoding

| Category | `human_review_label` | `target_binary` | Count | Share of `120` | Action |
|---|---|---:|---:|---:|---|
| Confirmed Highway | `highway` | `1` | **39** | 32.5% | Retained in binary outputs |
| Confirmed Service Road | `service_road` | `0` | **21** | 17.5% | Retained in binary outputs |
| Ambiguous | `ambiguous` | — | 48 | 40.0% | Excluded (never coerced) |
| Excluded | `excluded` | — | 12 | 10.0% | Excluded |
| **Original Queue Total** | All | — | **120** | **100.0%** | Verified unchanged (`SHA-256` matched) |

- **Binary Class Ratio (`highway : service_road`):** `39 : 21` (`65.0%` vs `35.0%`; imbalance ratio `1.86 : 1`).
- **Join Coverage (`(trajectory_id, gps_week, gps_tow_sec)`):** `60 / 60` (`100.0%` exact `1:1` match to `amazon_gnss_features_v2.csv`, `0` unmatched rows, all `60` rows `stream=precision` and `is_1hz_anchor=True`).

---

## 2. Dataset Dimensions & Column Separation (Leakage Prevention)

### Output 1: `human_verified_binary_dataset.csv` (`60 × 52`)
- **Identifiers & Split Keys (`10` cols — Keep OUT of `X`):** `queue_id, matched_osm_id, corridor_zone_id, corridor_context_label, trajectory_id, gps_week, gps_tow_sec, epoch_idx_in_traj, is_1hz_anchor, stream`
- **Human Audit Metadata (`5` cols — Keep OUT of `X`):** `review_priority_tier, review_status, verification_source, reviewer_notes, label_provenance`
- **Coordinates (`2` cols — Keep OUT of `X`):** `prec_lat_deg, prec_lon_deg`
- **Target Columns (`2` cols — Outcome `y`):** `human_review_label, target_binary` (`highway -> 1`, `service_road -> 0`)
- **Model Input Features (`33` cols — Precision GNSS `X` Only):** Imported strictly from `FEATURE_COLUMNS` in `build_seattle_gnss_features_v2.py`.

### Output 2: `human_verified_ml_features.csv` (`60 × 41`)
- Contains ONLY group/join keys (`queue_id, matched_osm_id, corridor_zone_id, trajectory_id, gps_week, gps_tow_sec`), binary targets (`human_review_label, target_binary`), and the `33` GNSS-only `FEATURE_COLUMNS`. Coordinates, OSM tags, road categories, OSM priors, `auto_review_label`, reference GNSS (`ref_*`), and reviewer text are completely absent.

---

## 3. Data Validation: Duplicates, Missingness, Infinities & Feature Distributions

- **Duplicate Record & Road-ID Check:** `0` duplicate rows, `0` duplicate `queue_id` (`60/60`), and `0` duplicate `matched_osm_id` (`60/60`: `39` `highway`, `21` `service_road`).
- **Infinite Values:** `0` across all `60 × 33` GNSS feature cells.
- **Audit Metadata Completeness (Left Verbatim Blank — Never Fabricated):** `verification_source` is blank on `60/60` binary rows (`100%`), and `reviewer_notes` is blank on `59/60` binary rows (`98.3%`).
- **Missing Values in `33` GNSS Features:** `28` features have `0` missing values (`0.0%`). Exactly `5` gated kinematic/geometry features have `1` missing value each (`1/60` = `1.67%`, all in the same low-displacement/low-speed `service_road` epoch): `road_grade_5s_pct`, `cog_rate_1s_deg_s`, `cog_rate_3s_deg_s`, `cog_circ_std_5s_deg`, `tortuosity_3s`. Model pipelines must fit median/zero imputation **strictly inside training folds**.

### Feature Summary & Class Medians (`33` Predictive GNSS Features)

| Feature | Dtype | Missing | Min | Median (`highway`, `n=39`) | Median (`service_road`, `n=21`) | Max |
|---|---|---:|---:|---:|---:|---:|
| `prec_sog_mps` | `float64` | 0 | 2.840 | 25.550 | 11.820 | 30.040 |
| `prec_vert_vel_mps` | `float64` | 0 | -1.530 | -0.200 | 0.040 | 0.900 |
| `prec_ehpe_m` | `float64` | 0 | 0.030 | 0.090 | 0.160 | 15.190 |
| `prec_evpe_m` | `float64` | 0 | 0.060 | 0.100 | 0.270 | 2.370 |
| `prec_pos_mode` | `int64` | 0 | 1.000 | 4.000 | 4.000 | 5.000 |
| `sog_diff_1s_mps` | `float64` | 0 | -1.750 | 0.000 | -0.020 | 2.070 |
| `accel_1s_mps2` | `float64` | 0 | -1.750 | 0.000 | -0.020 | 2.070 |
| `accel_3s_mps2` | `float64` | 0 | -1.320 | 0.010 | -0.107 | 1.403 |
| `jerk_1s_mps3` | `float64` | 0 | -1.800 | 0.030 | 0.030 | 1.260 |
| `delta_alt_1s_m` | `float64` | 0 | -1.454 | -0.214 | -0.000 | 1.088 |
| `delta_alt_5s_m` | `float64` | 0 | -6.910 | -1.013 | -0.026 | 6.271 |
| `path_dist_1s_m` | `float64` | 0 | 2.387 | 25.694 | 11.771 | 31.579 |
| `path_dist_5s_m` | `float64` | 0 | 3.366 | 128.938 | 56.747 | 149.833 |
| `road_grade_5s_pct` | `float64` | 1 | -8.829 | -0.906 | -0.049 | 8.063 |
| `cog_rate_1s_deg_s` | `float64` | 1 | 0.008 | 0.627 | 1.255 | 17.367 |
| `cog_rate_3s_deg_s` | `float64` | 1 | 0.000 | 0.916 | 0.583 | 16.756 |
| `cog_circ_std_5s_deg` | `float64` | 1 | 0.121 | 1.356 | 1.318 | 20.232 |
| `cog_circ_std_10s_deg` | `float64` | 0 | 0.152 | 3.655 | 2.252 | 31.813 |
| `tortuosity_3s` | `float64` | 1 | 1.000 | 1.000 | 1.000 | 1.039 |
| `tortuosity_10s` | `float64` | 0 | 1.000 | 1.002 | 1.003 | 1.195 |
| `sog_roll1s_mean_mps` | `float64` | 0 | 2.517 | 25.686 | 11.777 | 30.057 |
| `sog_roll1s_std_mps` | `float64` | 0 | 0.016 | 0.072 | 0.151 | 0.675 |
| `sog_roll5s_mean_mps` | `float64` | 0 | 0.679 | 25.802 | 11.237 | 30.026 |
| `sog_roll5s_std_mps` | `float64` | 0 | 0.032 | 0.280 | 0.445 | 1.947 |
| `sog_roll5s_min_mps` | `float64` | 0 | 0.020 | 25.510 | 9.000 | 29.840 |
| `sog_roll5s_max_mps` | `float64` | 0 | 3.450 | 26.420 | 12.620 | 30.530 |
| `sog_roll10s_mean_mps` | `float64` | 0 | 2.066 | 26.247 | 11.791 | 30.138 |
| `sog_roll10s_std_mps` | `float64` | 0 | 0.046 | 0.601 | 0.809 | 3.250 |
| `sog_roll30s_mean_mps` | `float64` | 0 | 3.045 | 24.784 | 9.944 | 30.601 |
| `sog_roll30s_std_mps` | `float64` | 0 | 0.344 | 1.121 | 2.254 | 7.012 |
| `stop_frac_10s` | `float64` | 0 | 0.000 | 0.000 | 0.000 | 0.390 |
| `ehpe_roll5s_mean_m` | `float64` | 0 | 0.030 | 0.086 | 0.137 | 13.164 |
| `ehpe_roll5s_max_m` | `float64` | 0 | 0.040 | 0.140 | 0.230 | 16.760 |

---

## 4. Potential Leakage & Data Quality Notes

1. **Verified Feature Isolation (`PASS`):** `0` OSM tags, `osm_prior_road_class`, `auto_review_label`, coordinates, `ref_*`, or `matched_osm_id` exist inside `FEATURE_COLUMNS` or `X`.
2. **Spatial & Corridor Proximity Leakage Risk:** `5` of `21` `1.5 km` UTM corridor zones (`UTM10N_1500M_E366_N3515`, `E366_N3516`, `E367_N3519`, `E367_N3520`, `E372_N3513`) contain both `highway` and `service_road` rows, and all `60` rows come from `4` trajectories. Random row splitting would leak corridor/drive context and must **not** be used.
3. **High-Speed `service_road` Outliers (`>= 20 m/s`, Preserved Verbatim):** `5` confirmed `service_road` rows (`HRQ_0073, HRQ_0011, HRQ_0111, HRQ_0017, HRQ_0018`: `matched_osm_id` `13866256, 958306660, 120054305, 958306669, 958306670`) exhibit freeway-range speeds (`23.92`–`25.89 m/s`), including Green Lake / I-5 watch-list rows (`HRQ_0011`, `HRQ_0017`, `HRQ_0018`; `HRQ_0016` was marked `ambiguous`). Per strict preservation rules, human labels were not altered; model developers should inspect error modes on these `5` rows explicitly rather than assuming uniform low speeds for all `service_road` records.
4. **Unpopulated `verification_source` / `reviewer_notes`:** Because source/notes metadata were blank for almost all rows in `seattle_human_review_decisions_v1.csv`, audit traceability relies on the `human_review_label` entries as recorded.

---

## 5. Group-Splitting Feasibility (`Do Not Use Random Row Splits`)

| Grouping Key | Total Distinct Groups | `highway` Groups | `service_road` Groups | Shared Mixed Groups | Evaluation Suitability |
|---|---:|---:|---:|---:|---|
| `matched_osm_id` | 60 | 39 | 21 | 0 | **Feasible (`5-fold` StratifiedGroupKFold):** Prevents identical OSM way IDs in train & test; minor spatial proximity if adjacent ways sit in same corridor. |
| `corridor_zone_id` (`1.5 km`) | 21 | 16 | 10 | 5 | **Feasible & Recommended (`5-fold` StratifiedGroupKFold):** Ensures zero spatial overlap (`1.5 km` disjoint corridors) between train & test, with `10` independent `service_road` corridors (`1–4` rows each). |
| `trajectory_id` | 4 | 4 | 4 | 4 | **Feasible (`4-fold` Leave-One-Trajectory-Out):** Tests cross-drive generalization, though trajectories overlap geographically in Seattle. |

### Distribution Across Trajectories (`human_review_label`)

| `trajectory_id` | `highway` (`1`) | `service_road` (`0`) | Total Binary |
|---|---:|---:|---:|
| **trajectory_01** | 13 | 5 | 18 |
| **trajectory_02** | 7 | 6 | 13 |
| **trajectory_03** | 9 | 3 | 12 |
| **trajectory_04** | 10 | 7 | 17 |

---

## 6. Final Dataset Readiness Assessment

- **Schema, Label Provenance & Leakage Readiness:** **READY** — All `60` binary records match `amazon_gnss_features_v2.csv` `1:1` (`0` duplicates, `0` infinities, `0` forbidden columns in `X`, exact `39` `highway` and `21` `service_road` verified labels).
- **Statistical Generalization Readiness:** **LIMITED / PILOT SCALE (`60` samples, `21` `service_road` segments across `10` corridors)** — Suitable for strictly grouped cross-validation (`corridor_zone_id` and `matched_osm_id`) to establish a transparent human-verified baseline, **not** sufficient for claiming production generalization without expanding verified multi-corridor `service_road` data.
- **Next Step (Awaiting User Approval):** With your approval, train baseline classifiers (e.g., class-balanced Logistic Regression / tree baseline) strictly on `human_verified_ml_features.csv` using `corridor_zone_id`-grouped and `matched_osm_id`-grouped cross-validation.
