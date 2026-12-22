# Exploratory Weak-Label Seattle Classifier Pilot Report

**Generated:** 2026-12-03 18:41:44 UTC  
**Model Status:** **EXPLORATORY & WEAK-LABEL-TRAINED ONLY**  
**Weak-Label Source:** `data/labels/seattle/amazon_gnss_manual_review_sample_v2_auto_review.csv` (`auto_review_label` on `stream=precision`)  
**Feature Source:** `data/processed/amazon_gnss/amazon_gnss_features_v2.csv` (`33` GNSS-only features from `build_seattle_gnss_features_v2.py`)  
**Pilot Dataset CSV:** `data/processed/amazon_gnss/seattle_weak_label_pilot_dataset.csv` (`31` rows × `45` cols)  

> [!WARNING]
> **Do NOT treat these metrics as validated performance or ground-truth accuracy.** This exploratory pilot uses user-accepted automated visual assessments (`auto_review_label`) on a tiny `31`-row stratified subset (`29` road IDs; only `6` `service_road` rows across `4` road IDs). Human manual review (`human_review_label`) is still required for validated training and evaluation.

---

## 1. Available Weak-Label Sample & Join Summary (`stream=precision`)

| Metric | Count | Distinct `matched_osm_id` | Notes |
|---|---:|---:|---|
| Total rows in auto-review CSV | 200 | — | Mixed `reference` (`106`) + `precision` (`94`) |
| `stream=precision` rows | 94 | — | Filtered strictly to precision stream |
| Excluded `ambiguous` (`precision`) | 63 | — | Excluded from binary pilot |
| **Usable `highway` (`precision`)** | **25** | **25** | `100%` exact join (`is_1hz_anchor=True`: `25`) |
| **Usable `service_road` (`precision`)** | **6** | **4** | `100%` exact join (`is_1hz_anchor=True`: `6`) |
| **Total binary pilot rows** | **31** | **29** | `0` unmatched keys, `0` road IDs shared across classes |

---

## 2. Grouped Holdout Split & Feature/Preprocessing Isolation

- **Split Method:** Deterministic class-stratified grouped holdout by `matched_osm_id` (`seed=42`, `test_group_frac=0.30`, minimum `1` distinct road ID per class in train and test).
- **Group Isolation Check:** Train distinct road IDs = `20` (`17` highway, `3` service_road); Test distinct road IDs = `9` (`8` highway, `1` service_road); intersection = **`0`**.
- **Train Rows:** `22` (`highway=17`, `service_road=5`).
- **Held-Out Test Rows:** `9` (`highway=8`, `service_road=1`).
- **Predictive `X` Columns:** Strictly the `33` `FEATURE_COLUMNS` from `build_seattle_gnss_features_v2.py`. `matched_osm_id`, coordinates, OSM priors, matched tags, review confidence, strata, and metadata were excluded from `X`.
- **Baseline Estimator:** Train-only median imputation + train-only z-score standardization + class-balanced L2-regularized Logistic Regression (`lambda=1.0`, Newton-IRLS converged in `8` iterations, `threshold=0.50`).

---

## 3. Held-Out Weak-Label Evaluation (Exploratory Only)

### Confusion Matrix (Held-Out Road IDs, `n = 9`)

| Actual Weak Label \ Predicted | Pred `service_road` (`0`) | Pred `highway` (`1`) | Support |
|---|---:|---:|---:|
| **Actual `service_road` (`0`)** | 1 | 0 | 1 |
| **Actual `highway` (`1`)** | 0 | 8 | 8 |

### Held-Out Metrics Against Weak Labels

| Class / Aggregate | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `highway` (`1`) | 1.000 | 1.000 | 1.000 | 8 |
| `service_road` (`0`) | 1.000 | 1.000 | 1.000 | 1 |
| **Macro Average** | 1.000 | 1.000 | **1.000** | 9 |
| Accuracy | — | — | 1.000 | 9 |

*(Training-set apparent reference — not for generalization claims: accuracy `1.000`, macro F1 `1.000`, `highway` F1 `1.000`, `service_road` F1 `1.000`.)*

### Held-Out Test Rows Detail

| `review_id` | `trajectory_id` | `gps_tow_sec` | `matched_osm_id` (group only) | Weak Label | P(highway) | Pred Label | Match Weak Label |
|---|---|---:|---:|---|---:|---|---|
| REV_0041 | trajectory_01 | 249145.0 | 214877950 | highway | 0.9909 | highway | True |
| REV_0157 | trajectory_01 | 253214.0 | 1259143188 | service_road | 0.3336 | service_road | True |
| REV_0081 | trajectory_02 | 406815.0 | 958306660 | highway | 0.9851 | highway | True |
| REV_0171 | trajectory_02 | 406881.0 | 4869198 | highway | 0.8354 | highway | True |
| REV_0043 | trajectory_02 | 409203.0 | 4810357 | highway | 0.9927 | highway | True |
| REV_0027 | trajectory_02 | 409224.0 | 879681128 | highway | 0.9969 | highway | True |
| REV_0174 | trajectory_03 | 156139.0 | 622519703 | highway | 0.9950 | highway | True |
| REV_0048 | trajectory_04 | 244208.0 | 428230615 | highway | 0.9894 | highway | True |
| REV_0031 | trajectory_04 | 244435.0 | 123889285 | highway | 0.9948 | highway | True |

### Largest Standardized Logistic Coefficients (Exploratory Inspection Only)

| Feature | Standardized Weight (+ favors `highway`) |
|---|---:|
| `sog_roll10s_mean_mps` | +0.4179 |
| `sog_roll5s_max_mps` | +0.3955 |
| `sog_roll30s_mean_mps` | +0.3859 |
| `path_dist_1s_m` | +0.3811 |
| `sog_roll5s_mean_mps` | +0.3784 |
| `prec_sog_mps` | +0.3761 |
| `path_dist_5s_m` | +0.3760 |
| `sog_roll5s_min_mps` | +0.3759 |

---

## 4. Key Limitations

1. **Weak Labels, Not Verified Ground Truth:** Labels come from `auto_review_label` (automated overhead imagery assessments), not human verification (`human_review_label`). Several rows in the manual-review package overlap or lie near ramp/frontage boundaries.
2. **Extreme Sample-Size Bottleneck (`service_road` = `4` road IDs):** Held-out evaluation on `service_road` rests on **`1` held-out `matched_osm_id`** (`1` row(s)), so held-out `service_road` precision/recall/F1 is heavily quantized and cannot establish statistical confidence.
3. **Stratified Sample Bias:** The 200-row sample intentionally oversamples edge cases (`highway_nominal`, `service_road_nominal`, `low_conf_or_high_snap`, `ref_prec_disagreement`), not real-world Seattle class priors.
4. **Unverified Multi-Epoch / Cross-Trajectory Generalization:** All `31` usable precision rows happen to fall on `is_1hz_anchor=True` and come from only `4` drive trajectories (`trajectory_01`–`04`). A single road-grouped holdout still allows points from the same trajectory (at distant timestamps) in train and test; full validation requires trajectory/corridor-disjoint human-verified datasets with substantially more distinct `service_road` segments.
