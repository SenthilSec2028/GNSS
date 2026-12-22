# Human-Verified Baseline Model Evaluation Report (Seattle GNSS)

**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Generated:** 2026-12-19 19:12:10 UTC  
**Input ML Dataset (Unmodified):** `data/processed/amazon_gnss/human_verified_ml_features.csv` (SHA-256: `7ebdf2fb9dfcd582...`, `60` samples: `39` `highway=1`, `21` `service_road=0`)  
**Predictive Features Used:** `33` precision GNSS-only `FEATURE_COLUMNS` (zero OSM tags, priors, coordinates, road IDs, or review metadata in `X`)  
**Primary CV Strategy:** `StratifiedGroupKFold(n_splits=5)` grouped by `corridor_zone_id` (`21` zones)  
**Secondary CV Comparison:** `StratifiedGroupKFold(n_splits=5)` grouped by `matched_osm_id` (`60` road IDs)  

> [!CAUTION]
> **Exploratory Research Benchmark Only (`n = 60`):** Both models are baseline prototypes on `60` human-verified points (`39` `highway`, `21` `service_road`) across `4` drive trajectories. Do **NOT** claim production-level accuracy or broad generalization from these metrics.

---

## 1. Pipeline Specification & Leakage Controls

- **Missing Values (`1` low-displacement `service_road` row missing `5` gated kinematic features):** Handled strictly inside CV training folds via `SimpleImputer(strategy='median')`.
- **Logistic Regression Pipeline:** `SimpleImputer(strategy='median') -> StandardScaler() -> LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)`.
- **Random Forest Pipeline:** `SimpleImputer(strategy='median') -> RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=42, n_jobs=1)` (no feature scaling applied).
- **Leakage Guarantees Verified:** `0` group overlap across every fold for both `corridor_zone_id` and `matched_osm_id`; both classes (`0` and `1`) appear in every training and validation fold; zero training-set accuracy is reported as evaluation performance; zero hyperparameter tuning was performed on CV results.

---

## 2. Grouped Cross-Validation Structure & Fold-Wise Results

### Primary Strategy: `corridor_zone_id` `StratifiedGroupKFold(n_splits=5)`

| Fold | Train `n` (`HW`/`SR`) | Val `n` (`HW`/`SR`) | Corridor Overlap | LogReg Val Acc | LogReg Val Macro F1 | LogReg Val `SR` Recall | RF Val Acc | RF Val Macro F1 | RF Val `SR` Recall |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 49 (32/17) | 11 (7/4) | 0 | 0.545 | 0.353 | 0.000 | 0.727 | 0.718 | 0.750 |
| 2 | 49 (31/18) | 11 (8/3) | 0 | 0.909 | 0.871 | 0.667 | 0.727 | 0.421 | 0.000 |
| 3 | 43 (29/14) | 17 (10/7) | 0 | 0.647 | 0.614 | 0.429 | 0.647 | 0.636 | 0.571 |
| 4 | 51 (34/17) | 9 (5/4) | 0 | 0.778 | 0.775 | 0.750 | 0.889 | 0.883 | 0.750 |
| 5 | 48 (30/18) | 12 (9/3) | 0 | 0.750 | 0.697 | 0.667 | 0.750 | 0.733 | 1.000 |

### Secondary Strategy: `matched_osm_id` `StratifiedGroupKFold(n_splits=5)`

| Fold | Train `n` (`HW`/`SR`) | Val `n` (`HW`/`SR`) | Road-ID Overlap | LogReg Val Acc | LogReg Val Macro F1 | LogReg Val `SR` Recall | RF Val Acc | RF Val Macro F1 | RF Val `SR` Recall |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48 (31/17) | 12 (8/4) | 0 | 0.583 | 0.368 | 0.000 | 0.667 | 0.400 | 0.000 |
| 2 | 48 (32/16) | 12 (7/5) | 0 | 0.833 | 0.812 | 0.600 | 0.833 | 0.812 | 0.600 |
| 3 | 48 (31/17) | 12 (8/4) | 0 | 0.667 | 0.556 | 0.250 | 0.917 | 0.911 | 1.000 |
| 4 | 48 (31/17) | 12 (8/4) | 0 | 0.750 | 0.748 | 1.000 | 0.667 | 0.657 | 0.750 |
| 5 | 48 (31/17) | 12 (8/4) | 0 | 0.750 | 0.748 | 1.000 | 0.833 | 0.829 | 1.000 |

---

## 3. Overall Performance: Mean Fold Metrics vs. Pooled Out-of-Fold (OOF) Metrics

| CV Grouping | Model | Aggregation | Accuracy | Macro F1 | `highway` (`1`) P / R / F1 | `service_road` (`0`) P / R / F1 |
|---|---|---|---:|---:|---|---|
| `corridor_zone_id` (Primary) | LogisticRegression | Mean ± SD (`5` folds) | 0.726 ± 0.137 | **0.662 ± 0.197** | 0.766 / 0.847 / 0.800 | 0.570 / 0.502 / 0.524 |
| `corridor_zone_id` (Primary) | LogisticRegression | Pooled OOF (`n=60`) | 0.717 | **0.668** | 0.750 / 0.846 / 0.795 | 0.625 / 0.476 / 0.541 |
| `corridor_zone_id` (Primary) | RandomForest | Mean ± SD (`5` folds) | 0.748 ± 0.088 | **0.678 ± 0.169** | 0.819 / 0.816 / 0.804 | 0.534 / 0.614 / 0.552 |
| `corridor_zone_id` (Primary) | RandomForest | Pooled OOF (`n=60`) | 0.733 | **0.707** | 0.795 / 0.795 / 0.795 | 0.619 / 0.619 / 0.619 |
| `matched_osm_id` (Secondary) | LogisticRegression | Mean ± SD (`5` folds) | 0.717 ± 0.095 | **0.647 ± 0.183** | 0.823 / 0.800 / 0.786 | 0.529 / 0.570 / 0.508 |
| `matched_osm_id` (Secondary) | LogisticRegression | Pooled OOF (`n=60`) | 0.717 | **0.685** | 0.775 / 0.795 / 0.785 | 0.600 / 0.571 / 0.585 |
| `matched_osm_id` (Secondary) | RandomForest | Mean ± SD (`5` folds) | 0.783 ± 0.112 | **0.722 ± 0.202** | 0.856 / 0.850 / 0.836 | 0.593 / 0.670 / 0.608 |
| `matched_osm_id` (Secondary) | RandomForest | Pooled OOF (`n=60`) | 0.783 | **0.759** | 0.825 / 0.846 / 0.835 | 0.700 / 0.667 / 0.683 |

### Pooled Out-of-Fold Confusion Matrices & Classification Reports (`corridor_zone_id` Primary CV)

| Model | `TN` (SR→SR) | `FP` (SR→HW) | `FN` (HW→SR) | `TP` (HW→HW) |
|---|---:|---:|---:|---:|
| **LogisticRegression** | 10 | 11 | 6 | 33 |
| **RandomForest** | 13 | 8 | 8 | 31 |

**LogisticRegression (Pooled OOF, Corridor CV):**
```text
                  precision    recall  f1-score   support

service_road (0)      0.625     0.476     0.541        21
     highway (1)      0.750     0.846     0.795        39

        accuracy                          0.717        60
       macro avg      0.688     0.661     0.668        60
    weighted avg      0.706     0.717     0.706        60
```

**RandomForest (Pooled OOF, Corridor CV):**
```text
                  precision    recall  f1-score   support

service_road (0)      0.619     0.619     0.619        21
     highway (1)      0.795     0.795     0.795        39

        accuracy                          0.733        60
       macro avg      0.707     0.707     0.707        60
    weighted avg      0.733     0.733     0.733        60
```

*(Visualization artifacts saved at `reports/visualizations/human_verified_confusion_matrices.png` and `reports/visualizations/human_verified_model_comparison.png`.)*

---

## 4. Model Comparison & Error Analysis

- **Which Model Performs Better (Multi-Metric View):** Under primary `corridor_zone_id` CV, **RandomForest** achieves higher pooled OOF Macro F1 (`RF=0.707` vs `LogReg=0.668`) and accuracy (`RF=0.733` vs `LogReg=0.717`), while secondary `matched_osm_id` CV yields (`RF=0.759` vs `LogReg=0.685`). Evaluating via Macro F1 and minority `service_road` F1/Recall is essential here because predicting majority `highway` (`65%` baseline) inflates accuracy.
- **Fold Consistency & Small-Sample Variance:** Across the 5 corridor folds (validation `n = 9–17`, `service_road` support = `3–7`), fold Macro F1 ranges from `0.353` to `0.871` (`SD = 0.197`) for Logistic Regression and `0.421` to `0.883` (`SD = 0.169`) for Random Forest. Flipping a single minority validation row changes fold `service_road` recall by `14%–33%`, demonstrating high evaluation variance.
- **Minority Class (`service_road`) Behavior & High-Speed Outliers:** Logistic Regression attains `service_road` OOF Recall `0.476` / Precision `0.625`; Random Forest attains `service_road` OOF Recall `0.619` / Precision `0.619`. Notably, `24` distinct OOF rows were misclassified by at least one model under `corridor_zone_id` CV (listed below), with mistakes concentrated on high-speed `service_road` records (`23.9–25.9 m/s`) and lower-speed `highway` ramp/transition epochs (`~5–16 m/s`).
- **Exploratory Scope Only:** Due to the `60`-sample size, `4`-trajectory ceiling, and concentrated error modes on ramp vs. frontage/watch-list transitions, these pipelines are strictly **exploratory research baselines**.

### Out-of-Fold Misclassified Samples (`corridor_zone_id` Primary CV, `24` Rows)

| `queue_id` | `matched_osm_id` | `corridor_zone_id` | Human Label | Speed (`m/s`) | `EHPE` (`m`) | LogReg Pred (`P_hw`) | RF Pred (`P_hw`) |
|---|---:|---|---|---:|---:|---|---|
| HRQ_0060 | 7992897 | `UTM10N_1500M_E367_N3520` | `highway` | 9.95 | 0.08 | `highway` (0.74) | `service_road` (0.19) |
| HRQ_0073 | 13866256 | `UTM10N_1500M_E366_N3515` | `service_road` | 23.92 | 1.48 | `highway` (0.80) | `highway` (0.54) |
| HRQ_0044 | 171121251 | `UTM10N_1500M_E366_N3515` | `service_road` | 5.62 | 1.67 | `highway` (0.68) | `service_road` (0.22) |
| HRQ_0086 | 98733142 | `UTM10N_1500M_E368_N3513` | `highway` | 25.53 | 15.19 | `service_road` (0.08) | `highway` (0.62) |
| HRQ_0070 | 623957752 | `UTM10N_1500M_E374_N3513` | `highway` | 19.07 | 0.26 | `service_road` (0.42) | `highway` (0.52) |
| HRQ_0043 | 770771941 | `UTM10N_1500M_E373_N3516` | `service_road` | 10.06 | 0.22 | `highway` (0.75) | `service_road` (0.23) |
| HRQ_0098 | 68526132 | `UTM10N_1500M_E369_N3526` | `highway` | 17.37 | 0.03 | `service_road` (0.28) | `service_road` (0.45) |
| HRQ_0093 | 1077917427 | `UTM10N_1500M_E368_N3522` | `service_road` | 17.04 | 0.03 | `service_road` (0.02) | `highway` (0.51) |
| HRQ_0011 | 958306660 | `UTM10N_1500M_E367_N3520` | `service_road` | 25.89 | 0.06 | `highway` (0.92) | `highway` (0.89) |
| HRQ_0058 | 4644191 | `UTM10N_1500M_E367_N3519` | `highway` | 24.52 | 0.07 | `highway` (0.65) | `service_road` (0.44) |
| HRQ_0059 | 4869198 | `UTM10N_1500M_E367_N3519` | `service_road` | 12.34 | 0.04 | `highway` (0.83) | `service_road` (0.38) |
| HRQ_0048 | 1418234829 | `UTM10N_1500M_E366_N3515` | `service_road` | 14.63 | 1.25 | `highway` (1.00) | `service_road` (0.35) |
| HRQ_0062 | 4864528 | `UTM10N_1500M_E367_N3520` | `highway` | 13.87 | 0.04 | `service_road` (0.08) | `service_road` (0.19) |
| HRQ_0052 | 393047829 | `UTM10N_1500M_E366_N3516` | `highway` | 10.79 | 0.09 | `service_road` (0.13) | `service_road` (0.16) |
| HRQ_0050 | 1418234828 | `UTM10N_1500M_E366_N3515` | `highway` | 18.86 | 0.86 | `service_road` (0.36) | `highway` (0.57) |
| HRQ_0111 | 120054305 | `UTM10N_1500M_E372_N3513` | `service_road` | 24.87 | 0.28 | `highway` (0.93) | `highway` (0.83) |
| HRQ_0023 | 454934768 | `UTM10N_1500M_E373_N3515` | `service_road` | 4.76 | 3.00 | `highway` (0.65) | `service_road` (0.12) |
| HRQ_0017 | 958306669 | `UTM10N_1500M_E367_N3520` | `service_road` | 24.09 | 0.05 | `highway` (0.63) | `highway` (0.73) |
| HRQ_0018 | 958306670 | `UTM10N_1500M_E367_N3520` | `service_road` | 24.26 | 0.04 | `highway` (0.87) | `highway` (0.77) |
| HRQ_0056 | 500021865 | `UTM10N_1500M_E367_N3514` | `highway` | 16.01 | 0.06 | `highway` (0.97) | `service_road` (0.39) |
| HRQ_0071 | 1179403036 | `UTM10N_1500M_E374_N3513` | `highway` | 20.32 | 0.35 | `highway` (0.78) | `service_road` (0.49) |
| HRQ_0072 | 1547023042 | `UTM10N_1500M_E374_N3513` | `highway` | 20.59 | 0.30 | `highway` (0.67) | `service_road` (0.47) |
| HRQ_0069 | 255858044 | `UTM10N_1500M_E373_N3517` | `service_road` | 16.48 | 0.04 | `highway` (0.60) | `highway` (0.72) |
| HRQ_0094 | 428088695 | `UTM10N_1500M_E368_N3522` | `service_road` | 14.61 | 0.04 | `service_road` (0.07) | `highway` (0.51) |

---

## 5. Feature Analysis (Computed Strictly Across Training Folds Only)

> **Interpretability Caution:** Rolling speed (`sog_roll*`), instantaneous speed (`prec_sog_mps`), and `path_dist_*` features are strongly collinear, and Gini importances / standardized weights are computed on only `43–51` training samples per fold. **These associations describe kinematic patterns used by the baseline fits—they are NOT causal proof of road type.**

### Logistic Regression Top 10 Standardized Coefficients (Mean ± SD Across `5` Corridor Training Folds)

| Rank | Feature | Mean Coefficient (+ favors `highway`) | SD Across Training Folds |
|---:|---|---:|---:|
| 1 | `cog_rate_3s_deg_s` | +0.6736 | 0.2058 |
| 2 | `cog_circ_std_10s_deg` | +0.6074 | 0.1874 |
| 3 | `prec_pos_mode` | -0.5160 | 0.3503 |
| 4 | `sog_roll10s_std_mps` | +0.4606 | 0.3373 |
| 5 | `cog_rate_1s_deg_s` | +0.3974 | 0.1569 |
| 6 | `prec_evpe_m` | -0.3872 | 0.2884 |
| 7 | `jerk_1s_mps3` | -0.3865 | 0.2375 |
| 8 | `path_dist_5s_m` | +0.3721 | 0.0428 |
| 9 | `sog_roll5s_mean_mps` | +0.3570 | 0.0475 |
| 10 | `sog_roll1s_mean_mps` | +0.3559 | 0.0438 |

### Random Forest Top 10 Gini Importances (Mean ± SD Across `5` Corridor Training Folds)

| Rank | Feature | Mean Importance | SD Across Training Folds |
|---:|---|---:|---:|
| 1 | `sog_roll5s_min_mps` | 0.0915 | 0.0124 |
| 2 | `sog_roll10s_mean_mps` | 0.0761 | 0.0106 |
| 3 | `sog_roll5s_max_mps` | 0.0695 | 0.0114 |
| 4 | `prec_sog_mps` | 0.0689 | 0.0115 |
| 5 | `path_dist_5s_m` | 0.0680 | 0.0048 |
| 6 | `sog_roll1s_mean_mps` | 0.0674 | 0.0094 |
| 7 | `sog_roll5s_mean_mps` | 0.0630 | 0.0038 |
| 8 | `path_dist_1s_m` | 0.0446 | 0.0035 |
| 9 | `sog_roll30s_mean_mps` | 0.0444 | 0.0079 |
| 10 | `delta_alt_5s_m` | 0.0350 | 0.0087 |

---

## 6. Saved Artifacts

- **Script:** `scripts/train_human_verified_baseline_models.py`
- **Report:** `reports/human_verified_baseline_model_evaluation.md`
- **Visualizations:** `reports/visualizations/human_verified_model_comparison.png`, `reports/visualizations/human_verified_confusion_matrices.png`
- **Saved Exploratory Model Pipelines:** `ml/models/seattle_exploratory_logreg_v1.joblib`, `ml/models/seattle_exploratory_rf_v1.joblib` *(fit reproducibly on all 60 verified samples strictly as exploratory research baselines after valid grouped CV; not for production inference)*
