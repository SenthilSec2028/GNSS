# Human-Verified Baseline Error Analysis & Model Interpretation Report

**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Generated:** 2026-12-19 19:20:44 UTC  
**Evaluated Dataset:** `data/processed/amazon_gnss/human_verified_ml_features.csv` (`60` samples: `39` `highway=1`, `21` `service_road=0`; `33` GNSS-only features)  
**Evaluation Methodology:** Reproduces exact primary `StratifiedGroupKFold(n_splits=5)` grouped by `corridor_zone_id` (`21` zones, `0` group overlap). All metrics and diagnostics use **strictly out-of-fold (OOF) validation predictions only** (`0` training predictions used, `0` new models trained).  

> [!CAUTION]
> **Evidence Discipline:** Observed GNSS measurements and model probabilities are distinguished explicitly from **possible interpretations**. No human-verified labels were changed, and performance on `n = 60` samples across `4` trajectories remains strictly exploratory.

---

## 1. Overall OOF Classification & Error Summary (`corridor_zone_id` 5-Fold CV)

| Model | Correctly Classified (`n=60`) | Misclassified (`n=60`) | True `highway` -> `service_road` (`FN`) | True `service_road` -> `highway` (`FP`) | Pooled Acc | Pooled Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | 43 | **17** | 6 / 39 (`15.4%`) | 11 / 21 (`52.4%`) | 0.717 | 0.668 |
| **Random Forest** | 44 | **16** | 8 / 39 (`20.5%`) | 8 / 21 (`38.1%`) | 0.733 | 0.707 |

- **Overlap Between Models:** `24` unique samples were misclassified by at least one baseline (`10` missed by **both** models, `7` missed only by Logistic Regression, `7` missed only by Random Forest; `36/60` = `60.0%` classified correctly by both).
- **Class Error Asymmetry:** Both baselines make more false-positive errors on `service_road` (`52.4%` missed by LogReg; `38.1%` missed by RF) than false-negative errors on `highway` (`15.4%` and `20.5%`).

*(See `reports/visualizations/human_verified_error_distribution.png` and `reports/visualizations/human_verified_misclassified_samples.png`.)*

---

## 2. Detailed Misclassified Samples (Separated by Error Direction)

### A. Logistic Regression — True `highway` (`1`) Predicted as `service_road` (`0`) [`FN = 6`]

| `queue_id` | `matched_osm_id` | `corridor_zone_id` | Speed (`m/s`) | 10s Mean Spd | `COG_std_10s` (`deg`) | `EHPE` (`m`) | `P(highway)` | Pred |
|---|---:|---|---:|---:|---:|---:|---:|---|
| HRQ_0050 | 1418234828 | `UTM10N_1500M_E366_N3515` | 18.86 | 15.96 | 8.89 | 0.86 | 0.359 | `service_road` |
| HRQ_0052 | 393047829 | `UTM10N_1500M_E366_N3516` | 10.79 | 13.54 | 3.69 | 0.09 | 0.129 | `service_road` |
| HRQ_0062 | 4864528 | `UTM10N_1500M_E367_N3520` | 13.87 | 13.01 | 8.14 | 0.04 | 0.078 | `service_road` |
| HRQ_0070 | 623957752 | `UTM10N_1500M_E374_N3513` | 19.07 | 18.70 | 7.99 | 0.26 | 0.416 | `service_road` |
| HRQ_0086 | 98733142 | `UTM10N_1500M_E368_N3513` | 25.53 | 25.31 | 0.41 | 15.19 | 0.084 | `service_road` |
| HRQ_0098 | 68526132 | `UTM10N_1500M_E369_N3526` | 17.37 | 16.26 | 0.49 | 0.03 | 0.282 | `service_road` |

### B. Logistic Regression — True `service_road` (`0`) Predicted as `highway` (`1`) [`FP = 11`]

| `queue_id` | `matched_osm_id` | `corridor_zone_id` | Speed (`m/s`) | 10s Mean Spd | `COG_std_10s` (`deg`) | `EHPE` (`m`) | `P(highway)` | Pred |
|---|---:|---|---:|---:|---:|---:|---:|---|
| HRQ_0011 | 958306660 | `UTM10N_1500M_E367_N3520` | 25.89 | 24.64 | 1.83 | 0.06 | 0.923 | `highway` |
| HRQ_0017 | 958306669 | `UTM10N_1500M_E367_N3520` | 24.09 | 23.83 | 1.41 | 0.05 | 0.632 | `highway` |
| HRQ_0018 | 958306670 | `UTM10N_1500M_E367_N3520` | 24.26 | 24.02 | 1.66 | 0.04 | 0.869 | `highway` |
| HRQ_0023 | 454934768 | `UTM10N_1500M_E373_N3515` | 4.76 | 5.63 | 0.92 | 3.00 | 0.647 | `highway` |
| HRQ_0043 | 770771941 | `UTM10N_1500M_E373_N3516` | 10.06 | 6.78 | 18.62 | 0.22 | 0.753 | `highway` |
| HRQ_0044 | 171121251 | `UTM10N_1500M_E366_N3515` | 5.62 | 7.69 | 18.33 | 1.67 | 0.677 | `highway` |
| HRQ_0048 | 1418234829 | `UTM10N_1500M_E366_N3515` | 14.63 | 9.79 | 31.81 | 1.25 | 0.996 | `highway` |
| HRQ_0059 | 4869198 | `UTM10N_1500M_E367_N3519` | 12.34 | 17.09 | 8.27 | 0.04 | 0.827 | `highway` |
| HRQ_0069 | 255858044 | `UTM10N_1500M_E373_N3517` | 16.48 | 15.94 | 4.15 | 0.04 | 0.598 | `highway` |
| HRQ_0073 | 13866256 | `UTM10N_1500M_E366_N3515` | 23.92 | 24.05 | 2.25 | 1.48 | 0.795 | `highway` |
| HRQ_0111 | 120054305 | `UTM10N_1500M_E372_N3513` | 24.87 | 25.00 | 1.50 | 0.28 | 0.930 | `highway` |

### C. Random Forest — True `highway` (`1`) Predicted as `service_road` (`0`) [`FN = 8`]

| `queue_id` | `matched_osm_id` | `corridor_zone_id` | Speed (`m/s`) | 10s Mean Spd | `COG_std_10s` (`deg`) | `EHPE` (`m`) | `P(highway)` | Pred |
|---|---:|---|---:|---:|---:|---:|---:|---|
| HRQ_0052 | 393047829 | `UTM10N_1500M_E366_N3516` | 10.79 | 13.54 | 3.69 | 0.09 | 0.157 | `service_road` |
| HRQ_0056 | 500021865 | `UTM10N_1500M_E367_N3514` | 16.01 | 15.86 | 22.56 | 0.06 | 0.390 | `service_road` |
| HRQ_0058 | 4644191 | `UTM10N_1500M_E367_N3519` | 24.52 | 23.96 | 0.20 | 0.07 | 0.443 | `service_road` |
| HRQ_0060 | 7992897 | `UTM10N_1500M_E367_N3520` | 9.95 | 8.46 | 17.55 | 0.08 | 0.187 | `service_road` |
| HRQ_0062 | 4864528 | `UTM10N_1500M_E367_N3520` | 13.87 | 13.01 | 8.14 | 0.04 | 0.187 | `service_road` |
| HRQ_0071 | 1179403036 | `UTM10N_1500M_E374_N3513` | 20.32 | 20.15 | 8.26 | 0.35 | 0.493 | `service_road` |
| HRQ_0072 | 1547023042 | `UTM10N_1500M_E374_N3513` | 20.59 | 20.58 | 8.32 | 0.30 | 0.470 | `service_road` |
| HRQ_0098 | 68526132 | `UTM10N_1500M_E369_N3526` | 17.37 | 16.26 | 0.49 | 0.03 | 0.453 | `service_road` |

### D. Random Forest — True `service_road` (`0`) Predicted as `highway` (`1`) [`FP = 8`]

| `queue_id` | `matched_osm_id` | `corridor_zone_id` | Speed (`m/s`) | 10s Mean Spd | `COG_std_10s` (`deg`) | `EHPE` (`m`) | `P(highway)` | Pred |
|---|---:|---|---:|---:|---:|---:|---:|---|
| HRQ_0011 | 958306660 | `UTM10N_1500M_E367_N3520` | 25.89 | 24.64 | 1.83 | 0.06 | 0.887 | `highway` |
| HRQ_0017 | 958306669 | `UTM10N_1500M_E367_N3520` | 24.09 | 23.83 | 1.41 | 0.05 | 0.733 | `highway` |
| HRQ_0018 | 958306670 | `UTM10N_1500M_E367_N3520` | 24.26 | 24.02 | 1.66 | 0.04 | 0.767 | `highway` |
| HRQ_0069 | 255858044 | `UTM10N_1500M_E373_N3517` | 16.48 | 15.94 | 4.15 | 0.04 | 0.720 | `highway` |
| HRQ_0073 | 13866256 | `UTM10N_1500M_E366_N3515` | 23.92 | 24.05 | 2.25 | 1.48 | 0.537 | `highway` |
| HRQ_0093 | 1077917427 | `UTM10N_1500M_E368_N3522` | 17.04 | 16.24 | 0.30 | 0.03 | 0.513 | `highway` |
| HRQ_0094 | 428088695 | `UTM10N_1500M_E368_N3522` | 14.61 | 15.35 | 0.63 | 0.04 | 0.513 | `highway` |
| HRQ_0111 | 120054305 | `UTM10N_1500M_E372_N3513` | 24.87 | 25.00 | 1.50 | 0.28 | 0.833 | `highway` |

---

## 3. Difficult Road Case Investigation (`HRQ_0011`, `HRQ_0017`, `HRQ_0018`, `HRQ_0073`, `HRQ_0111`)

All five cases were labeled `service_road` during human review and were predicted as `highway` out-of-fold by **both** Logistic Regression and Random Forest:

| `queue_id` | OSM ID | Corridor & Trajectory | Human Label | `sog` (`m/s`) | `roll30s` (`m/s`) | `accel_1s` | `cog_r3s` | `EHPE` / `mode` | Snap / Conf | OSM Highway Context (Audit Only) | LogReg / RF `P(hw)` |
|---|---:|---|---|---:|---:|---:|---:|---|---|---|---:|
| **HRQ_0011** | 958306660 | `UTM10N_1500M_E367_N3520` (trajectory_02) | `service_road` | 25.89 | 20.94 | +0.20 | 0.81 | 0.06m / m4 | 1.82m / 0.63 | `service` | 0.92 / 0.89 |
| **HRQ_0017** | 958306669 | `UTM10N_1500M_E367_N3520` (trajectory_04) | `service_road` | 24.09 | 20.60 | +0.16 | 0.93 | 0.05m / m4 | 0.15m / 0.63 | `service` | 0.63 / 0.73 |
| **HRQ_0018** | 958306670 | `UTM10N_1500M_E367_N3520` (trajectory_04) | `service_road` | 24.26 | 20.92 | +0.17 | 1.00 | 0.04m / m4 | 1.04m / 0.55 | `service` | 0.87 / 0.77 |
| **HRQ_0073** | 13866256 | `UTM10N_1500M_E366_N3515` (trajectory_01) | `service_road` | 23.92 | 25.18 | +0.09 | 1.55 | 1.48m / m5 | 10.65m / 0.32 | `motorway` | 0.80 / 0.54 |
| **HRQ_0111** | 120054305 | `UTM10N_1500M_E372_N3513` (trajectory_03) | `service_road` | 24.87 | 25.77 | -0.04 | 0.09 | 0.28m / m3 | 5.10m / 0.92 | `motorway` | 0.93 / 0.83 |

### Case-by-Case Evidence vs. Possible Explanations
1. **`HRQ_0011` (`958306660`), `HRQ_0017` (`958306669`), `HRQ_0018` (`958306670`) — Green Lake / I-5 Corridor:**
   - **Observed GNSS & Match Evidence:** Speeds are **`24.09–25.89 m/s` (`~54–58 mph`)**, `30 s` rolling mean speed is `20.60–20.94 m/s` with positive longitudinal acceleration (`+0.16 to +0.20 m/s^2`) and steady southbound heading (`~181°–183°`, `cog_rate_3s = 0.81–1.00 deg/s`). Position quality is very high (`prec_ehpe_m = 0.04–0.06 m`, `prec_pos_mode = 4`), HMM snap distances are tight (`0.15–1.82 m`), and nearby `motorway` ways lie ~`50 m` away (`HRQ_0016` on adjacent `958306658` was marked `ambiguous` during human review).
   - **Assessment:** **Genuine classification difficulty / potential label boundary ambiguity** rather than receiver multipath drift. Because GNSS quality and snap alignment are tight while speed matches freeway cruise, GNSS-only kinematics alone cannot distinguish a ~55 mph dedicated express/transit access corridor from a freeway lane without external road topology.
2. **`HRQ_0073` (`13866256`, Downtown Seattle I-5 / 8th Ave Corridor):**
   - **Observed GNSS & Match Evidence:** Sustained freeway-range speed (`prec_sog_mps = 23.92 m/s`, `sog_roll30s_mean_mps = 25.18 m/s`, `cog_rate_3s = 1.55 deg/s`) with degraded precision uncertainty (`prec_ehpe_m = 1.48 m`, `prec_pos_mode = 5`), **large HMM snap distance (`10.65 m`) and low match confidence (`0.32`)**, while OSM context shows `highway=motorway` flanked by `8th Avenue` (`tertiary`, `29 m`) and `Convention Place` (`42 m`). LogReg predicts `highway` (`0.80`), RF barely tips `highway` (`0.54`).
   - **Assessment:** **Possible map-matching / overpass projection error combined with label ambiguity.** The elevated `10.65 m` snap distance and `0.32` confidence score in a multi-level downtown freeway/surface stack suggest the precision trajectory may reflect mainline travel near an underlying local/transit connector.
3. **`HRQ_0111` (`120054305`, Mercer Island I-90 Corridor):**
   - **Observed GNSS & Match Evidence:** Steady freeway speed (`24.87 m/s`, `sog_roll30s = 25.77 m/s`, `accel_1s = -0.04 m/s^2`, `cog_rate_3s = 0.09 deg/s`), low position error (`prec_ehpe_m = 0.28 m`), `snap = 5.10 m` (`conf = 0.92`), OSM tag `motorway`, nearby `North Mercer Way` (`tertiary`, `44 m`) and `service` (`60 m`). Both models predict `highway` (`0.93` / `0.83`).
   - **Assessment:** **Genuine kinematic overlap / potential label ambiguity** (or review ambiguity around an adjacent I-90 ramp/frontage collector). Kinematically, every speed, distance, and heading indicator matches straight mainline freeway cruising.

---

## 4. Feature Interpretation & Collinearity Analysis

*(Visualized in `reports/visualizations/human_verified_feature_importance_analysis.png`; computed across training folds only without causal claims.)*

1. **Rolling Speed & Path Distance Cluster (`|r| = 0.908–1.000`):** `prec_sog_mps`, `sog_roll1s/5s/10s/30s_mean_mps`, `sog_roll5s_min/max_mps`, `path_dist_1s_m`, and `path_dist_5s_m` (`sog_roll5s_mean_mps <-> path_dist_5s_m` has `r = 1.000`) carry nearly identical signal. Random Forest splits Gini importance across these 8 correlated features (`0.044–0.092` each, totaling over half of top-10 importance), making individual ranks among speed windows unstable across folds.
2. **Heading & COG Stability Cluster (`|r| = 0.872–0.965`):** `cog_rate_3s_deg_s` (`+0.674` LogReg mean coef), `cog_circ_std_10s_deg` (`+0.607`), and `cog_rate_1s_deg_s` (`+0.397`) strongly correlate (`r = 0.965` between `cog_rate_3s` and `cog_circ_std_5s`). Positive linear coefficients partly reflect curved `motorway_link` ramps in the `highway` class (`25` ramp candidates in queue) paired with collinearity adjustments against rolling speed.
3. **Position Uncertainty Cluster (`prec_ehpe_m <-> ehpe_roll5s_mean_m`, `r = 0.903`):** Logistic Regression assigns negative linear coefficients to `prec_pos_mode` (`-0.516`) and `prec_evpe_m` (`-0.387`). While urban alleys often have slightly worse urban-canyon reception, extreme `EHPE` outliers on highways cause catastrophic linear mistakes—most visibly **`HRQ_0086`** (`highway` at `25.53 m/s`, `EHPE = 15.19 m`, `LogReg P(hw) = 0.08` vs `RF P(hw) = 0.62`).
4. **Acceleration & Movement Stability:** `sog_roll10s_std_mps` (`+0.461` LogReg) and `jerk_1s_mps3` (`-0.387`) show higher fold-to-fold standard deviation (`0.24–0.34`) and contribute mostly secondary separation on transition segments rather than consistent standalone rules.

---

## 5. Model Confidence Analysis

*(Visualized in `reports/visualizations/human_verified_confidence_analysis.png`.)*

| Metric (OOF `n = 60`) | Logistic Regression | Random Forest |
|---|---:|---:|
| High-confidence predictions (`P >= 0.80` or `<= 0.20`) | 37 / 60 | 36 / 60 |
| **High-confidence errors** | **8** | **5** |
| Borderline predictions (`0.35 < P < 0.65`) | 9 / 60 | 13 / 60 |
| Borderline errors | 5 | 8 |
| Mean predicted confidence on correct samples | 0.856 | 0.819 |
| Mean predicted confidence on misclassified samples | 0.782 | 0.670 |

- **Overconfident Linear Errors:** Logistic Regression produces **`8` high-confidence errors** (`P(hw) >= 0.80` or `<= 0.20`), including `HRQ_0048` (`service_road`, `P(hw)=1.00`), `HRQ_0086` (`highway`, `P(hw)=0.08`), `HRQ_0059` (`P=0.83`), `HRQ_0011` (`P=0.92`), and `HRQ_0111` (`P=0.93`) due to linear extrapolation of standardized outliers.
- **Milder Calibration in Random Forest:** Random Forest produces **`5` high-confidence errors** (`P(hw) >= 0.80` or `<= 0.20`), clustering more difficult/ambiguous rows inside the intermediate confidence band (`0.35 < P < 0.65`: `13` predictions, `8` errors).

---

## 6. Limitations & Dataset Improvement Recommendations

### Methodological Limitations
1. **Small Sample Size (`n = 60`, `21` `service_road`):** Cannot support complex models or confident calibration curves; 1–2 outlier roads shift macro F1 by > `0.03`.
2. **Missing Audit Provenance Metadata:** `verification_source` (`60/60` blank) and `reviewer_notes` (`59/60` blank) limit post-hoc resolution of potential label ambiguities like `HRQ_0073`, `HRQ_0111`, and `HRQ_0011/17/18`.
3. **Fundamental GNSS-Only Physical Overlap:** Vehicles on `55 mph` grade-separated transit lanes or ramps share nearly identical speed/heading profiles with mainline highways unless network topology or multi-epoch context is separated cleanly.

### Concrete Recommendations to Improve the Dataset
1. **Re-audit the 5 High-Speed `service_road` Cases (`HRQ_0011`, `HRQ_0017`, `HRQ_0018`, `HRQ_0073`, `HRQ_0111`) + Record `verification_source` & `reviewer_notes`:** Independently verify street-level/aerial imagery and overpass geometry on these 5 records (without altering saved baseline reports) and populate `verification_source` and concise notes for every future review.
2. **Expand True `service_road` Sampling Across New Trajectories & Corridors:** Collect additional trajectories covering distinct parallel frontage roads and public access alleys across more `1.5 km` corridors so `service_road` representation grows beyond `21` segments / `10` zones.
3. **Sample Multiple Disjoint Points Carefully & Consider Longer Pre-Horizon Context:** Rather than sampling only single 1 Hz snapshots where a freeway ramp slows to `10 m/s` (`HRQ_0060`, `HRQ_0052`, `HRQ_0062`), include longer upstream/downstream speed/grade transitions (e.g., `60 s` approach context) strictly within corridor-disjoint trajectories—only after expanding sample size.
