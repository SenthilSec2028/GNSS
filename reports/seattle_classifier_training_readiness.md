# Seattle GNSS Classifier — Training Readiness Report

**Date:** 2026-12-03  
**Scope:** Assessment of [amazon_gnss_trajectory_labels_v2.csv](file:///E:/GNSS/data/labels/seattle/amazon_gnss_trajectory_labels_v2.csv), [seattle_roads_labeled_v2.geojson](file:///E:/GNSS/data/labels/seattle/seattle_roads_labeled_v2.geojson), [amazon_gnss_manual_review_sample_v2_auto_review.csv](file:///E:/GNSS/data/labels/seattle/amazon_gnss_manual_review_sample_v2_auto_review.csv), and existing `scripts/` + `ml/` modules.

> [!IMPORTANT]
> **Current Readiness Verdict: NOT READY FOR FINAL SUPERVISED TRAINING OR BENCHMARKING.**  
> All existing labels must be kept strictly separated by provenance:
> 1. **OSM-derived priors** (`ref_v2_road_class`, `prec_v2_road_class` in `amazon_gnss_trajectory_labels_v2.csv`) — deterministic map-matched OSM categories, **not** verified ground truth.
> 2. **Automated preliminary imagery assessments** (`auto_review_label` in `amazon_gnss_manual_review_sample_v2_auto_review.csv`) — visual Esri `z=18` screening on a stratified 200-row diagnostic sample, **not** ground truth.
> 3. **Human-verified labels** (`human_review_label`) — **currently `0 / 200` completed**.

---

## 1. Recommended Leakage-Free GNSS-Only Feature Set

To train a model that classifies vehicle movement from GNSS observables (rather than memorizing Seattle GPS coordinates or leaking the OSM rules used to derive the priors), **strictly separate features from target/map-matching provenance**.

### A. Allowed GNSS-Only Predictive Features (Derived from `prec_*` Stream)

| Feature Group | Specific Features | Physical / Modeling Rationale |
|---|---|---|
| **Instantaneous Kinematics** | `prec_sog_mps`, `prec_vert_vel_mps`, `sog_abs_diff` | Highways sustain higher speeds; service roads show stop-and-go & lower speeds |
| **Temporal Derivatives (10 Hz, within `trajectory_id`)** | `accel_mps2` ($\Delta \text{sog}/\Delta t$), `jerk_mps3` ($\Delta a/\Delta t$), `speed_diff_1s`, `speed_diff_3s`, `speed_diff_5s` | Captures ramp acceleration/deceleration and frequent braking on service roads |
| **Circular Heading & Curvature Dynamics** | Speed-gated `cog_rate_deg_per_s` ($\Delta_{\text{circ}}\text{cog}/\Delta t$ when `prec_sog_mps >= 1.5 m/s`), `turning_curvature_rad_per_m`, `path_tortuosity` (chord/path ratio over 3s, 5s, 10s) | Service roads, alleys, and ramps exhibit sharper, more frequent turns than straight freeway mainlines |
| **Rolling Temporal Windows** *(1s, 3s, 5s, 10s, 30s — causal or centered depending on online vs. offline target)* | Rolling mean, std, min, max, IQR, and zero-speed fraction (`sog < 0.5 m/s`) | Distinguishes sustained highway cruise from urban intersections & service-road stops |
| **Relative Vertical / Grade Dynamics** | `delta_alt_1s_m`, `delta_alt_5s_m`, `road_grade_pct` ($\Delta \text{alt} / \Delta s$) | Captures ramp/viaduct climbs without leaking absolute Seattle elevation |
| **GNSS Receiver Quality Context** | `prec_ehpe_m`, `prec_evpe_m`, `prec_pos_mode`, rolling `ehpe` mean/max | Lets the model down-weight noisy kinematics during urban-canyon/tunnel multipath |

> [!CAUTION]
> **Attitude Columns (`prec_roll_deg`, `prec_pitch_deg`, `prec_yaw_deg`):** `trajectory_01` and `trajectory_02` (`155,902` rows / `50.9%`) are **100% `NaN`**, whereas `trajectory_03` and `trajectory_04` (`150,312` rows / `49.1%`) have `0` nulls. Exclude `Roll`/`Pitch`/`Yaw` from any model trained across all 4 trajectories (otherwise `NaN` acts as a trajectory-ID shortcut); use them only in a separate `trajectory_03 + 04` ablation.

### B. Strictly Excluded Columns (Leakage, Shortcut & Provenance Risks)

| Excluded Columns | Reason for Exclusion |
|---|---|
| `prec_matched_osm_id`, `prec_matched_highway`, `prec_matched_name`, `ref_matched_*` | Directly encodes or identifies the OSM feature used to compute `road_class` (**100% label leakage**) |
| `prec_v2_*`, `ref_v2_*`, `category_agreement`, `road_id_agreement`, `flag_*`, `prior_provenance` | Target prior columns, rules, and diagnostic agreement/quality flags |
| `prec_snap_dist_m`, `prec_cand_count`, `prec_conf_score`, `prec_ambiguity_m` *(and `ref_*`)* | Produced by the HMM map-matcher that selected the OSM prior; exclude from any **GNSS-only** classifier *(can only be tested in a separate map-context experiment where candidate features are computed neutrally, without target-class tags)* |
| `osm_service_subtype`, `osm_access`, `osm_maxspeed`, `osm_lanes`, `osm_oneway` | OSM-derived tags directly tied to the v2 label mapping rules |
| `prec_lat_deg`, `prec_lon_deg`, `prec_alt_m` | Absolute coordinates cause spatial memorization because all 4 trajectories share `432–551` of the same Seattle `osm_id`s |
| `ref_lat_deg`, `ref_lon_deg`, `ref_sog_mps`, `ref_cog_deg`, `ref_ehpe_m`, `ref_pos_mode`, `ref_vert_vel_mps` | Higher-grade reference-receiver stream; unavailable at inference time on a test receiver |
| `trajectory_id`, `gps_week`, `gps_tow_sec` | Sequence/session identifiers for grouping & rolling-window computation only—never direct features |

---

## 2. Recommended Split Strategy (No Random Row Splits)

Random row-level splitting is **invalid** for two reasons observed directly in the Seattle data:
1. **10 Hz temporal & 1 Hz HMM autocorrelation:** Adjacent `0.1 s` rows share nearly identical kinematics and identical step-interpolated HMM tags (`10`-row blocks). Random splits leak adjacent epochs across train and test.
2. **Heavy route overlap across the 4 trajectories:** All 4 runs cover the same Greater Seattle corridor and share **`432` to `551` matched `osm_id`s** out of `571–707` per trajectory (`trajectory_03` and `trajectory_04` share `551` roads).

### Recommended Dual Evaluation Protocol

1. **Primary Split — Spatial Block / Corridor Holdout (`GroupKFold` by spatial grid / road cluster):**
   - Partition the Seattle region into contiguous **spatial grid blocks** (e.g., `1 km × 1 km` or `2 km × 2 km` UTM tiles in `EPSG:32610`) or road-corridor clusters, with an **exclusion buffer** (`>= 200 m` or `>= 30 s` at block boundaries) so rolling windows do not cross split boundaries.
   - Verify that every fold contains both `highway` and `service_road` segments—crucial because `service_road` epochs only span `6–20` unique `osm_id`s per trajectory (`trajectory_01`: `6`, `trajectory_02`: `20`, `trajectory_03`: `7`, `trajectory_04`: `11`).
2. **Secondary Split — Leave-One-Trajectory-Out Cross-Validation (4 folds):**
   - Train on 3 trajectories, validate/test on the held-out `trajectory_id`. Tests cross-day temporal, traffic, and GNSS-error-regime generalization (`trajectory_04` has the strongest urban-canyon scatter), while acknowledging shared road overlap.
3. **Window-Boundary Rule:** Compute all rolling windows and temporal derivatives **inside** each `trajectory_id` (and trim/isolate split edges) before feeding samples to train/val/test.

---

## 3. Handling Ambiguous Labels, Class Imbalance & the 200-Row Manual-Review Sample

### A. Ambiguous Labels (`86.5%` of Epochs)
* In [amazon_gnss_trajectory_labels_v2.csv](file:///E:/GNSS/data/labels/seattle/amazon_gnss_trajectory_labels_v2.csv) (`306,214` rows):
  * `ambiguous`: `264,834` Prec (`86.49%`) / `264,904` Ref (`86.51%`)
  * `highway`: `34,990` Prec (`11.43%`) / `34,670` Ref (`11.32%`) — includes `11,740` Prec / `11,720` Ref `motorway_link` ramps
  * `service_road`: `6,390` Prec (`2.09%`) / `6,640` Ref (`2.17%`)
* **Recommendation:**
  * **Binary core formulation (Stage 1):** Train initially on clean non-ambiguous subsets (`highway` vs. `service_road`, filtering out `ambiguous` and noisy flags `flag_prec_snap_gt_25m`, `flag_prec_conf_lt_0_5`, `flag_ref_prec_class_disagreement` during *training*, while **retaining** flagged/challenging epochs in a separate stress-test evaluation slice). Report metrics **with and without `motorway_link` ramps**, since ramps behave kinematically halfway between freeways and service roads.
  * **Rejection / 3-class handling at inference:** Surface arterials (`primary`/`secondary`/`tertiary`/`residential`, `84.7%` of all Seattle driving) will occur in real deployment! Either add a **probability confidence / abstention threshold** (`max_prob < τ → "ambiguous / uncertain"`) or train a secondary **One-vs-Rest / 3-class** (`highway`, `service_road`, `other_surface_ambiguous`) model so city streets aren't forced into false `highway` or `service_road` predictions.

### B. Severe Class Imbalance (`~5.5 : 1` Highway-to-Service Epoch Ratio, Few Unique Service Roads)
* Even after excluding `ambiguous`, `highway` (`34,990`) outnumbers `service_road` (`6,390`) by **`5.48 : 1`**, and `service_road` comes from **very few distinct road segments** (`6–20` `osm_id`s per run).
* **Recommendations:**
  * Use **class weights** (`scale_pos_weight` / `class_weight="balanced"`) or **segment-balanced sampling** (cap max epochs per `(trajectory_id, osm_id)` or sample at `1 Hz` instead of `10 Hz` so stationary stops on a single downtown alley don't dominate the `service_road` class).
  * **Do NOT apply SMOTE** in 10 Hz feature space across raw rows (it fabricates synthetic points between correlated sequences and leaks across time).
  * Evaluate primarily with **PR-AUC, Macro-F1, per-class Precision/Recall, and segment-level accuracy**, never overall accuracy.

### C. Role of the 200-Row Stratified Manual-Review Sample
* The 200-row sample ([amazon_gnss_manual_review_sample_v2_working.csv](file:///E:/GNSS/data/labels/seattle/amazon_gnss_manual_review_sample_v2_working.csv)) is **stratified across 5 edge-case strata** (`highway_nominal`: 48, `ambiguous_nominal`: 48, `low_conf_or_high_snap`: 48, `service_road_nominal`: 36, `ref_prec_disagreement`: 20).
* **Never** use it to estimate dataset-wide class priors or treat it as a representative random test set.
* Once human-verified (`human_review_label` filled), use it strictly as:
  1. A **prior-calibration audit** (measuring how reliable the v2 OSM priors actually are per stratum, especially for `service_road` where `auto_review` conflicted with `prior_road_class` on `40 / 52` rows!).
  2. A **diagnostic edge-case benchmark** (reporting stratified recall/confusion on verified `highway`, `service_road`, and `ambiguous` points).

---

## 4. Minimum Additional Labels & Evidence Required Before Meaningful Training

Our blind `z=18` imagery audit exposed why training directly on current unverified v2 OSM priors would be misleading—especially for `service_road` (`72.2%` disagreement between `auto_review_label` and `prior_road_class` in `service_road_nominal`). Before supervised training/evaluation is scientifically meaningful, we need:

1. **Complete Human Verification of the 200-Row Package (`human_review_label`):**
   - Resolve the **`72` Priority 1 conflicts**, **`11` Priority 2 `service_road` alleys** (using street-level imagery such as Mapillary/Streetside/Street View to verify public service road vs. private driveway/arterial), and **`18` Priority 3 shadow/overpass/tunnel-lid points** (using the continuous `amazon_gnss_all_trajectories.csv` paths in QGIS).
2. **Broader Geographic Diversity of Verified `service_road` Corridors:**
   - Currently, verified-candidate `service_road` segments are heavily concentrated in a few Bellevue downtown alleys and I-5 shoulder edges (`6–20` unique `osm_id`s per trajectory). A classifier needs **diverse parallel frontage roads, highway-adjacent service drives, and public alleys across multiple corridors** (at least `30–50+` distinct verified `service_road` segments across independent spatial blocks) so it doesn't overfit to one downtown alley's speed profile (`0–11 m/s`).
3. **Tunnel & Overpass Provenance Rule:**
   - Decide explicitly whether underground tunnel epochs (`REV_0005`, `REV_0009`, `REV_0038`, `REV_0039`, `REV_0150` — confirmed by continuous trajectory path entering/exiting freeway portals) are labeled `highway` (functional truth) or excluded/flagged due to GNSS dropout (`prec_pos_mode` / `prec_ehpe_m`).

---

## 5. Audit of Existing Scripts: US-101-Specific vs. Seattle Compatibility

| Script | Scope | Can Reuse Unchanged for Seattle? | Specific Incompatibilities / Issues |
|---|---|---|---|
| [scripts/prepare_us101.py](file:///E:/GNSS/scripts/prepare_us101.py) | US-101 NGSIM | **No** | Hardcodes NGSIM 18-column schema (`Vehicle_ID`, `Frame_ID`, `Local_X`, `Global_X`, `v_Vel` in ft/s, `Lane_ID`) and 3 US-101 filenames |
| [scripts/collect_us101_osm_roads.py](file:///E:/GNSS/scripts/collect_us101_osm_roads.py) | US-101 LA OSM | **No** | Hardcodes `US-101.shp`, `EPSG:2229` → `EPSG:32611` (LA UTM 11N; Seattle is `EPSG:32610`), and omits `residential`/`tertiary` |
| [scripts/map_match_us101.py](file:///E:/GNSS/scripts/map_match_us101.py) | US-101 LA | **No** | Hardcodes `Global_X`/`Global_Y` (`EPSG:2229` → `EPSG:32611`), NGSIM schema, and stateless nearest-road matching |
| [scripts/build_ml_dataset.py](file:///E:/GNSS/scripts/build_ml_dataset.py) | US-101 ML | **No** *(high risk)* | Hardcodes NGSIM columns + ft-to-m conversions, **and puts `matched_highway`, `matched_lanes_num`, `matched_maxspeed_kmh`, `matched_oneway_bin`, `nearest_distance_m`, `confidence_score`, `ambiguity_margin_m` in `PREDICTIVE_FEATURE_COLS`**, which would cause **direct OSM prior leakage** on Seattle |
| [scripts/collect_seattle_osm_roads.py](file:///E:/GNSS/scripts/collect_seattle_osm_roads.py) | Seattle OSM (Overpass) | **Superseded** | Relies on Overpass endpoints that repeatedly timed out; superseded by `extract_seattle_osm_pbf.py` |
| [scripts/extract_seattle_osm_pbf.py](file:///E:/GNSS/scripts/extract_seattle_osm_pbf.py) | Seattle OSM (PBF) | **Use with caution** | Seattle-ready, but lacks an overwrite guard on `seattle_roads.geojson` / `seattle_osm_validation_report.md` |
| [scripts/standardize_amazon_gnss.py](file:///E:/GNSS/scripts/standardize_amazon_gnss.py) | Seattle GNSS | **Yes (Seattle)** | Cleanly produces `amazon_gnss_all_trajectories.csv` |
| [scripts/run_seattle_map_matching.py](file:///E:/GNSS/scripts/run_seattle_map_matching.py) | Seattle HMM | **Yes (Seattle)** | Note: runs Viterbi at `1 Hz` (`step_sample=10`) and repeats decisions across `10`-epoch blocks |
| `ml/training/*.py` & `ml/inference/*.py` | ML package | **Not implemented** | Currently `# TODO` stubs only; `GNSSPredictor.CLASSES` hardcodes 2 classes (`["highway", "service_road"]`) with no `ambiguous` / rejection handling |

---

## 6. Recommended Next Sequence (After Human Review Completes)

1. Complete human verification in [amazon_gnss_manual_review_sample_v2_working.csv](file:///E:/GNSS/data/labels/seattle/amazon_gnss_manual_review_sample_v2_working.csv).
2. Audit `human_review_label` vs. `prior_road_class` and `auto_review_label` to validate which v2 OSM prior rules (`motorway`, `motorway_link`, `unspecified` `service`, `alley`) are reliable enough for weak supervision.
3. Build a new Seattle-specific, leakage-free feature engineering script (e.g., `scripts/build_seattle_ml_features.py` or implementing `ml/training/features.py` without OSM/map-matching target leakage) using spatial-block + Leave-One-Trajectory-Out splits.
4. Train baseline models (`LogisticRegression`, `XGBoost` / `LightGBM`) with segment-balanced sampling and evaluate against both held-out spatial blocks and the human-verified review set.
