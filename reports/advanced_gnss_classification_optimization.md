# Advanced GNSS + Road-Network Classification Optimization Report

**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Generated:** 2026-12-20 13:31:10 UTC (runtime `121.5s`)  
**Outputs:** `data/labels/seattle/seattle_advanced_predictions_v1.csv`, `reports/visualizations/advanced_model_comparison.png`, `advanced_feature_importance.png`, `advanced_prediction_confidence.png`  

> [!IMPORTANT]
> **Three Strictly Separated Evidence Tiers:** (1) **Human-Verified Evaluation** (`n = 60` v1 segments, `39` HW / `21` SR, `corridor_zone_id` grouped OOF — **only** ground-truth benchmark); (2) **Weak-Label Agreement** (Hierarchical WS v2 vs. v1 & ML consensus — NOT real-world accuracy); (3) **Unverified Automated Predictions** (`n = 200` candidates, `label_provenance = automated_unverified_prediction`).

---

## 1. Data & Methodology Audit (Task 1)

- **v1 Weak-Supervision Flaws Identified:** Found **`15`** LF pairs with `|r| >= 0.55` (led by `lf_osm_highway_tag <-> lf_road_connectivity` `r=+0.814` and `lf_gnss_speed_level <-> lf_gnss_speed_stability` `r=+0.775`). Redundant OSM/speed rules caused **`40/48` (`83.3%`)** of v1 `ambiguous` urban arterials and **`74` non-frontage streets > `60 m` from any motorway** to be dumped into `SERVICE_ROAD`. Slow `motorway_link` ramps (`HRQ_0060`) were outvoted by 4 correlated GNSS rules, and `lf_trajectory_continuity` had only `0.417` `SERVICE_ROAD` precision (`HRQ_0073` short `7 m` motorway segment).
- **Core Data Constraints:** Only `60` binary human-verified segments exist (`39` HW / `21` SR across `21` spatial zones), and `0` unreviewed `highway=service` ways remain in the 4 Seattle trajectories.
- **Leakage Protections Enforced:** Zero coordinates (`lat/lon`), zero reference GNSS (`ref_*`), zero OSM target-prior labels (`osm_prior_road_class`), zero `auto_review_label`, and zero human labels enter Track A or Track B feature matrices (`assert` verified against forbidden tokens).

---

## 2. Advanced Prediction-Time Feature Engineering (Task 2)

- **Track A — Pure GNSS-Only (`46` features):** `33` base precision-GNSS features (`amazon_gnss_features_v2.csv`) + `10` derived kinematic ratios (`speed_cv_10s`, `speed_ratio_1s_30s`, `speed_iqr_proxy_5s`, `cog_consistency_5s_10s`, `cog_rate_ratio_1s_3s`, `accel_smoothness_gap_mps2`, `evpe_share`, `straightness_10s`, `stop_and_go_index`, `temp_speed_consistency`) + `3` strictly causal `10 s` (`<= t`, same trajectory) distribution features (`sog_p90_p10_10s_mps`, `accel_abs_mean_10s_mps2`, `cog_rate_p90_10s_deg_s`).
- **Track B — Multimodal GNSS + Road Network Geometry/Topology (`62` features):** Track A + `16` prediction-time map geometry/topology features from `seattle_roads_labeled_v2.geojson` and precision match QC (`road_length_m`, `way_sinuosity`, `conn_total_neighbors`, `conn_hw_neighbors`, `conn_local_neighbors`, `conn_hw_fraction`, `conn_local_fraction`, `junction_density_per_100m`, `road_continuity_same_hw_ratio`, `prox_min_mw_dist_m_cap200`, `prox_hw_ways_within_30m`, `prox_mw_parallel_int`, `prox_parallel_nonhw_within_15m_int`, `precision_anchor_count_1hz`, `prec_snap_dist_m`, `prec_conf_score`).

---

## 3. Hierarchical Weak Supervision v2 (`URBAN_ARTERIAL_OR_COLLECTOR`, Task 3)

Consolidated v1's 10 correlated rules into **4 de-correlated families** (`OSM class/access`, `endpoint topology`, `motorway proximity`, `unified GNSS kinematics`) with a `motorway_link` ramp safeguard and **Level-2 separation** of `SERVICE_ROAD` vs. `URBAN_ARTERIAL_OR_COLLECTOR` vs. `UNCERTAIN`:

- **v1 `60` Verified Binary Check (Eval-Only):** Covered **`46/60`** (`76.7%`), Selective Acc **`0.935`**, Selective Macro F1 **`0.892`**.

### v1 `120` Reviewed Rows vs. Hierarchical WS v2 Class *(Checks Ambiguous Conflation Reduction)*

| v1 Human Label | `HIGHWAY` | `SERVICE_ROAD` | `UNCERTAIN` | `URBAN_ARTERIAL_OR_COLLECTOR` |
|---|---:|---:|---:|---:|
| `ambiguous` | 3 | 19 | 19 | 7 |
| `excluded` | 2 | 4 | 5 | 1 |
| `highway` | 36 | 0 | 3 | 0 |
| `service_road` | 3 | 7 | 8 | 3 |

- **`q200` Hierarchical WS v2 Distribution:** `HIGHWAY`=60, `SERVICE_ROAD`=12, **`URBAN_ARTERIAL_OR_COLLECTOR`=67**, `UNCERTAIN`=61. (Compare v1 WS: `64` HW, `117` SR, `19` ABSTAIN — **eliminating mass conflation of urban arterials into `SERVICE_ROAD`**!)

---

## 4. Human-Verified Grouped CV Model Comparison, Calibration & Ensembles (Tasks 4 & 5)

All models use class weighting / balanced sample weights, strict `corridor_zone_id` `5`-fold `StratifiedGroupKFold` (`0` overlap), and **grouped inner `3`-fold Platt sigmoid calibration** (`n = 60` human-verified only):

| Track & Model | Acc (Cal) | **Macro F1 (Raw / Cal)** | `HW` F1 | `SR` F1 (`SR` Rec) | Brier (Raw → Cal) | ECE (Raw → Cal) | `5`-Repeat Shuffled Macro F1 |
|---|---:|---|---:|---|---|---|---|
| Track A (46 GNSS): `LogisticRegression` | 0.700 | 0.730 / **0.531** | 0.812 | 0.250 (0.14) | 0.197 → 0.208 | 0.187 → 0.163 | — |
| Track A (46 GNSS): `RandomForest` | 0.817 | 0.744 / **0.785** | 0.867 | 0.703 (0.62) | 0.160 → 0.168 | 0.087 → 0.075 | — |
| Track A (46 GNSS): `ExtraTrees` | 0.817 | 0.769 / **0.785** | 0.867 | 0.703 (0.62) | 0.142 → 0.147 | 0.030 → 0.058 | — |
| Track A (46 GNSS): `HistGradientBoosting` | 0.800 | 0.749 / **0.754** | 0.860 | 0.647 (0.52) | 0.175 → 0.157 | 0.184 → 0.074 | — |
| Track A (46 GNSS): `GradientBoosting` | 0.783 | 0.764 / **0.717** | 0.854 | 0.581 (0.43) | 0.158 → 0.165 | 0.128 → 0.104 | — |
| Track A Ensemble: Soft Cal Avg | 0.767 | 0.759 / **0.702** | 0.841 | 0.562 (0.43) | 0.143 → 0.160 | 0.059 → 0.094 | — |
| — | — | — | — | — | — | — | — |
| Track B (62 Multi): `LogisticRegression` | 0.800 | 0.812 / **0.744** | 0.864 | 0.625 (0.48) | 0.124 → 0.149 | 0.101 → 0.160 | **0.722 ± 0.043** |
| Track B (62 Multi): `RandomForest` | 0.833 | 0.769 / **0.802** | 0.881 | 0.722 (0.62) | 0.123 → 0.124 | 0.095 → 0.054 | **0.790 ± 0.042** |
| Track B (62 Multi): `ExtraTrees` | 0.800 | 0.812 / **0.762** | 0.857 | 0.667 (0.57) | 0.111 → 0.113 | 0.091 → 0.060 | **0.785 ± 0.028** |
| Track B (62 Multi): `HistGradientBoosting` | 0.817 | 0.764 / **0.770** | 0.874 | 0.667 (0.52) | 0.182 → 0.159 | 0.183 → 0.053 | **0.736 ± 0.068** |
| Track B (62 Multi): `GradientBoosting` | 0.817 | 0.807 / **0.770** | 0.874 | 0.667 (0.52) | 0.139 → 0.165 | 0.090 → 0.151 | **0.752 ± 0.048** |
| Track B Ensemble: Soft Raw Vote | 0.833 | **0.812** | 0.875 | 0.750 (0.71) | 0.122 | 0.050 | — |
| Track B Ensemble: **Soft Cal Avg** | 0.817 | **0.778** | 0.871 | 0.686 (0.57) | **0.135** | **0.092** | **0.750 ± 0.045** |
| Track B **Conservative (`>=4/5` & `0.35/0.65`)** | 0.872 | **0.809** *(Cov `78.3%`, Abs `21.7%`)* | 0.919 | 0.700 (0.54) | — | — | `n_cov=47/60` (`[[7,6],[0,34]]`) |

### Additional Ablations (In-Fold Feature Selection & Weak-Label Augmentation)
- **Track B + In-Fold `ScaledLinearSelector` (`median`):** Mean Macro F1 across 5 models (Cal) = **`0.780`** (best: `GradientBoosting` = `0.818`).
- **Track B Weak-Label Augmentation (`+69` high-conf WS2 `q200` rows inside train folds ONLY, eval strictly on `v60`):** Soft-Cal Ensemble Macro F1 = **`0.778`** (vs. pure human-trained **`0.778`**; Brier `0.109` vs. `0.135`). Note: weak-label augmentation is **not** used in final predictions unless it strictly improves human-verified OOF generalization.

*(See `reports/visualizations/advanced_model_comparison.png` and `reports/visualizations/advanced_feature_importance.png`.)*

---

## 5. Automated Error Investigation (`Track B` Soft-Cal Ensemble OOF, `n = 60`, Task 6)

- **False `HIGHWAY` (`true=SR, pred=HW`):** **`9`** rows: `HRQ_0011` (service, 25.9m/s, p=0.68), `HRQ_0017` (service, 24.1m/s, p=0.58), `HRQ_0018` (service, 24.3m/s, p=0.57), `HRQ_0044` (motorway_link, 5.6m/s, p=0.77), `HRQ_0048` (motorway_link, 14.6m/s, p=0.85), `HRQ_0059` (motorway_link, 12.3m/s, p=0.71), `HRQ_0069` (primary_link, 16.5m/s, p=0.56), `HRQ_0073` (motorway, 23.9m/s, p=0.86), `HRQ_0111` (motorway, 24.9m/s, p=0.84)
- **False `SERVICE_ROAD` (`true=HW, pred=SR`):** **`2`** rows: `HRQ_0052` (motorway_link, 10.8m/s, p=0.44), `HRQ_0060` (motorway_link, 9.9m/s, p=0.50)
- **High-Confidence Errors (`|p - 0.5| >= 0.25`):** **`4`** rows: `HRQ_0044` (true=service_road, pred=HIGHWAY, p=0.77), `HRQ_0048` (true=service_road, pred=HIGHWAY, p=0.85), `HRQ_0073` (true=service_road, pred=HIGHWAY, p=0.86), `HRQ_0111` (true=service_road, pred=HIGHWAY, p=0.84)
- **Errors by Trajectory:** `trajectory_01`=3/18 (17%), `trajectory_02`=3/13 (23%), `trajectory_03`=2/12 (17%), `trajectory_04`=3/17 (18%)
- **Errors by OSM Highway Environment:** `motorway`=2/21, `motorway_link`=5/22, `primary`=0/4, `primary_link`=1/1, `residential`=0/1, `secondary`=0/1, `service`=3/8, `tertiary`=0/2
- **Corridor Concentration (Errors):** `UTM10N_1500M_E367_N3520`=4, `UTM10N_1500M_E366_N3515`=3, `UTM10N_1500M_E366_N3516`=1, `UTM10N_1500M_E367_N3519`=1, `UTM10N_1500M_E373_N3517`=1, `UTM10N_1500M_E372_N3513`=1
- **Primary Root Causes:** (1) High-speed `service_road` boundary labels (`HRQ_0011/0017/0018/0073/0111` — overlapping highway speeds & motorway geometry, likely map-match/label boundary ambiguity), (2) slow curved `motorway_link` ramps mimicking local speeds, and (3) small `v60` training folds (`n=43–51`, `14–18` `SR`).

---

## 6. Conservative Automated Predictions on `200` Additional Candidates (Task 7)

- **`HIGHWAY`:** **`56`** (`28.0%`)
- **`SERVICE_ROAD`:** **`11`** (`5.5%`)
- **`URBAN_ARTERIAL_OR_COLLECTOR`:** **`67`** (`33.5%` — kept separate from `SERVICE_ROAD`!)
- **`UNCERTAIN`:** **`66`** (`33.0%` — unforced!)

*(See `reports/visualizations/advanced_prediction_confidence.png`.)*

---

## 7. Minimal Human Involvement — Top `10` Most Informative Uncertain Candidates (Task 8)

You do **not** need to review all `200` roads. Only these `10` highest-informativeness `UNCERTAIN` cases are flagged (`top10_informative = True`):

| `queue_id` | `osm_highway` | Category | Zone (`New?`) | Cal `P(HW)` / Agree | Why Uncertain | Evidence That Resolves It | Safe Exclude? |
|---|---|---|---|---|---|---|---|
| `HRQ_0160` | `secondary` | `frontage_parallel_candidate` | `UTM10N_1500M_E366_N3515` (`False`) | `0.50` / `3/5` | `cal_p_hw=0.50, agree=3/5, ws2=UNCERTAIN(l1_abstain(n=1,agree=1.00)), conflicts=gnss_vs_multimodal_track_conflict` | Check curb/access driveways & frontage vs. through-arterial signage | `Yes — safely exclude from binary training until resolved` |
| `HRQ_0178` | `primary` | `frontage_parallel_candidate` | `UTM10N_1500M_E367_N3520` (`False`) | `0.53` / `3/5` | `cal_p_hw=0.53, agree=3/5, ws2=UNCERTAIN(l1_abstain(n=1,agree=1.00)), conflicts=gnss_vs_multimodal_track_conflict` | Check curb/access driveways & frontage vs. through-arterial signage | `Yes — safely exclude from binary training until resolved` |
| `HRQ_0201` | `primary` | `frontage_parallel_candidate` | `UTM10N_1500M_E373_N3517` (`False`) | `0.46` / `3/5` | `cal_p_hw=0.46, agree=3/5, ws2=UNCERTAIN(l1_abstain(n=0,agree=0.00)), conflicts=gnss_vs_multimodal_track_conflict` | Check curb/access driveways & frontage vs. through-arterial signage | `Yes — safely exclude from binary training until resolved` |
| `HRQ_0196` | `primary` | `frontage_parallel_candidate` | `UTM10N_1500M_E373_N3517` (`False`) | `0.46` / `3/5` | `cal_p_hw=0.46, agree=3/5, ws2=UNCERTAIN(l1_abstain(n=0,agree=0.00)), conflicts=gnss_vs_multimodal_track_conflict` | Check curb/access driveways & frontage vs. through-arterial signage | `Yes — safely exclude from binary training until resolved` |
| `HRQ_0129` | `motorway_link` | `highway_ramp_link` | `UTM10N_1500M_E366_N3515` (`False`) | `0.42` / `3/5` | `cal_p_hw=0.42, agree=3/5, ws2=HIGHWAY(level1_highway_associated), conflicts=ramp_kinematic_conflict;ws2_vs_ml_disagree` | Aerial/street-level check of ramp gore & controlled-access signage | `Yes — safely exclude from binary training until resolved` |
| `HRQ_0197` | `primary` | `frontage_parallel_candidate` | `UTM10N_1500M_E373_N3517` (`False`) | `0.38` / `3/5` | `cal_p_hw=0.38, agree=3/5, ws2=UNCERTAIN(l1_abstain(n=1,agree=1.00)), conflicts=gnss_vs_multimodal_track_conflict` | Check curb/access driveways & frontage vs. through-arterial signage | `Yes — safely exclude from binary training until resolved` |
| `HRQ_0192` | `primary` | `frontage_parallel_candidate` | `UTM10N_1500M_E367_N3521` (`True`) | `0.38` / `4/5` | `cal_p_hw=0.38, agree=4/5, ws2=UNCERTAIN(l1_abstain(n=0,agree=0.00)), conflicts=gnss_vs_multimodal_track_conflict` | Check curb/access driveways & frontage vs. through-arterial signage | `Yes — safely exclude from binary training until resolved` |
| `HRQ_0155` | `motorway_link` | `highway_ramp_link` | `UTM10N_1500M_E374_N3513` (`False`) | `0.52` / `3/5` | `cal_p_hw=0.52, agree=3/5, ws2=UNCERTAIN(l1_abstain(n=1,agree=1.00))` | Aerial/street-level check of ramp gore & controlled-access signage | `Yes — safely exclude from binary training until resolved` |
| `HRQ_0195` | `primary` | `frontage_parallel_candidate` | `UTM10N_1500M_E373_N3517` (`False`) | `0.42` / `4/5` | `cal_p_hw=0.42, agree=4/5, ws2=UNCERTAIN(l1_abstain(n=0,agree=0.00)), conflicts=gnss_vs_multimodal_track_conflict` | Check curb/access driveways & frontage vs. through-arterial signage | `Yes — safely exclude from binary training until resolved` |
| `HRQ_0126` | `motorway_link` | `highway_ramp_link` | `UTM10N_1500M_E366_N3515` (`False`) | `0.42` / `4/5` | `cal_p_hw=0.42, agree=4/5, ws2=HIGHWAY(level1_highway_associated), conflicts=ws2_vs_ml_disagree` | Aerial/street-level check of ramp gore & controlled-access signage | `Yes — safely exclude from binary training until resolved` |

---

## 8. Integrity Verification & Key Limitations

- **Preserved Artifacts Verified Byte-Identical (SHA-256):** **`17 / 17`** (`PASS`).
- **Random Row Splitting Used:** `0` (all CV & calibration splits grouped strictly by `corridor_zone_id`).
- **Generalization Warning:** Even with road-network topology and Platt calibration, binary ML models remain trained on **`n = 60`** verified roads (`21` `service_road`s). Treat `q200` predictions as conservative automated triage/weak labels — **not** production-grade ground truth.
