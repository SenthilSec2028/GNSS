# Human-Verified GNSS Nested Grouped CV Validation Report (Step 7)

**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Generated:** 2026-12-19 20:19:24 UTC  
**Clean Baseline Feature Dataset (Unmodified):** `data/processed/amazon_gnss/human_verified_ml_features.csv` (SHA-256: `7ebdf2fb9dfcd582...`, `60` samples × `33` base GNSS features, `39` Highway / `21` Service Road)  
**Engineered Dataset (Audited Only):** `data/processed/amazon_gnss/human_verified_engineered_features.csv` (SHA-256: `08dcba732a736e59...`)  
**Nested CV Design:** Outer `5`-fold `StratifiedGroupKFold` (`corridor_zone_id`, `21` spatial zones, `0` overlap) × Inner `3`-fold `StratifiedGroupKFold` (`corridor_zone_id`, `0` overlap).  

> [!IMPORTANT]
> **Core Validation Verdict:** Step 6's exploratory `0.780` Macro F1 (`C_LogRegSel_RF`) **is NOT stably confirmed** under rigorous nested and multi-partition validation. Under `5×3` nested grouped CV on the identical primary corridor split, `C_LogRegSel_RF` achieves Pooled Macro F1 **`0.780`** (vs. `B_Orig33_RF` **`0.707`**; Meta-Selection among `{A..D}` inside inner CV yields **`0.744`**), and across `5` shuffled nested spatial partitions `C_LogRegSel_RF` averages **`0.729`** versus **`0.734`** for unpruned `33`-feature Random Forest (`B`).

---

## 1. Methodology Audit of Step 6 (`engineer_human_verified_features.py` & `evaluate_reduced_feature_models.py`)

Inspection of Step 6 source code identified the following strengths and methodological weaknesses:

1. **Correlation Screening & Engineered Features (`engineer_human_verified_features.py`):** Pearson/Spearman matrices (`|r| > 0.90` pairs) and screening of the 9 candidate engineered features (6 retained, 3 rejected) were computed across **all `60` rows**. Although unsupervised (`0` target/label leakage), dataset-wide screening still introduces mild feature-design selection bias. **Correction in Step 7:** Nested validation uses strictly the `33` base GNSS features from `human_verified_ml_features.csv`, completely avoiding engineered-feature screening bias.
2. **In-Fold Preprocessing & Feature Selection (`evaluate_reduced_feature_models.py`):** `SimpleImputer(median)`, `TrainingCorrelationPruner`, `ScaledLinearSelector`, `SelectFromModel(RF)`, and `StandardScaler` executed strictly inside `sklearn.pipeline.Pipeline` per training fold with zero validation leakage. Two subtle edge weaknesses were identified: (a) `TrainingCorrelationPruner` keeps columns greedily in schema order (earlier columns like `prec_sog_mps` survive unconditionally while later collinear columns are discarded without target or variance ranking), and (b) when `stop_frac_10s` has zero training-fold variance (its sole nonzero sample sits in validation), `np.corrcoef` emits `RuntimeWarning: invalid value encountered in divide`. **Correction in Step 7:** `SafeCorrelationPruner` cleanly filters constant training-fold columns prior to correlation calculation.
3. **Absence of Nested Evaluation / Post-Hoc Selection Bias ('Winner's Curse'):** Although each Step 6 pipeline used fixed default hyperparameters without grid search, Step 6 evaluated **`12` feature-set/model configurations** on **one deterministic unshuffled `5`-fold split (`shuffle=False`)** and highlighted the single highest score (`C_LogRegSel33 + RF`: `0.780`). Evaluating a single partition combined with picking the post-hoc winner overstates expected out-of-sample generalization on `n = 60`.
4. **`threshold='median'` Boundary Fragility:** Removing a single constant column (`stop_frac_10s`) before `ScaledLinearSelector(threshold='median')` shifts the median cutoff from `17` features (`0.780` Macro F1) to `16` features (`0.796`), demonstrating single-sample fragility under a hard rank cutoff.

---

## 2. Nested Grouped Cross-Validation Structure Verification

All `5` outer folds and all `15` inner (`5 × 3`) folds were feasible without dropping classes or leaking spatial corridor zones (`0` overlap everywhere):

| Outer Fold | Train `n` (HW / SR, Zones) | Val `n` (HW / SR, Zones) | Outer Group Overlap | Inner 3-Fold `n` Range (Min Minority `SR`) | Inner Overlap |
|---:|---|---|---:|---|---:|
| 1 | 49 (32 / 17, 18z) | 11 (7 / 4, 3z) | **0** | Tr `28–36` (`SR >= 9`), Va `13–21` (`SR >= 4`) | **0** |
| 2 | 49 (31 / 18, 17z) | 11 (8 / 3, 4z) | **0** | Tr `28–35` (`SR >= 10`), Va `14–21` (`SR >= 5`) | **0** |
| 3 | 43 (29 / 14, 16z) | 17 (10 / 7, 5z) | **0** | Tr `28–30` (`SR >= 9`), Va `13–15` (`SR >= 4`) | **0** |
| 4 | 51 (34 / 17, 16z) | 9 (5 / 4, 5z) | **0** | Tr `29–37` (`SR >= 9`), Va `14–22` (`SR >= 4`) | **0** |
| 5 | 48 (30 / 18, 17z) | 12 (9 / 3, 4z) | **0** | Tr `28–34` (`SR >= 9`), Va `14–20` (`SR >= 4`) | **0** |

---

## 3. Primary Nested 5×3 Grouped CV Evaluation Metrics (`n = 60` Outer OOF)

### Pooled Outer Out-of-Fold Metrics & Mean Outer-Fold ± SD

| Model | Features / Fold | Pooled Acc | Macro P / R | **Pooled Macro F1** | Weighted F1 | `HW` F1 | `SR` P / R / F1 | Mean Outer Macro F1 ± SD | Confusion Matrix `[SR, HW]` |
|---|---:|---:|---|---:|---:|---:|---|---|---|
| A. Original 33-feature Logistic Regression | 33 | 0.700 | 0.668 / 0.659 | **0.663** | 0.696 | 0.775 | 0.579 / 0.524 / 0.550 | 0.656 ± 0.199 | `[[11, 10], [8, 31]]` |
| B. Original 33-feature Random Forest | 33 | 0.733 | 0.707 / 0.707 | **0.707** | 0.733 | 0.795 | 0.619 / 0.619 / 0.619 | 0.678 ± 0.169 | `[[13, 8], [8, 31]]` |
| C. Logistic Regression-based Selection + RF | 17–19 (17.4) | 0.800 | 0.780 / 0.780 | **0.780** | 0.800 | 0.846 | 0.714 / 0.714 / 0.714 | 0.786 ± 0.116 | `[[15, 6], [6, 33]]` |
| D. Correlation-Pruned Feature Set + RF | 17–22 (18.8) | 0.717 | 0.694 / 0.705 | **0.698** | 0.720 | 0.773 | 0.583 / 0.667 / 0.622 | 0.701 ± 0.105 | `[[14, 7], [10, 29]]` |
| Meta-Selector (Inner-CV Choice Among A/B/C/D) | 17–33 (23.4) | 0.767 | 0.744 / 0.744 | **0.744** | 0.767 | 0.821 | 0.667 / 0.667 / 0.667 | 0.744 ± 0.100 | `[[14, 7], [7, 32]]` |

### Outer-Fold Breakdown (Selected Hyperparameters, Selected Feature Count, Fold Scores)

| Fold (`n`, `HW/SR`) | A (`Orig33 LogReg`): Param / `k` / Macro F1 | B (`Orig33 RF`): Param / `k` / Macro F1 | C (`LogRegSel+RF`): Param / `k` / Macro F1 (SR Rec) | D (`CorrPruned+RF`): Param / `k` / Macro F1 (SR Rec) |
|---|---|---|---|---|
| 1 (`11`, `7/4`) | `alpha=1.0` / `33` / **0.353** | `depth=None,leaf=1` / `33` / **0.718** | `a=1.0,thr=0.75*median,leaf=1` / `19` / **0.817** (1.00) | `r=0.85,leaf=1` / `17` / **0.633** (0.75) |
| 2 (`11`, `8/3`) | `alpha=4.0` / `33` / **0.871** | `depth=None,leaf=1` / `33` / **0.421** | `a=0.25,thr=median,leaf=2` / `17` / **0.694** (0.33) | `r=0.85,leaf=1` / `17` / **0.694** (0.33) |
| 3 (`17`, `10/7`) | `alpha=4.0` / `33` / **0.582** | `depth=None,leaf=2` / `33` / **0.636** | `a=1.0,thr=median,leaf=1` / `17` / **0.636** (0.57) | `r=0.90,leaf=2` / `18` / **0.636** (0.57) |
| 4 (`9`, `5/4`) | `alpha=1.0` / `33` / **0.775** | `depth=None,leaf=2` / `33` / **0.883** | `a=1.0,thr=median,leaf=1` / `17` / **0.883** (0.75) | `r=0.90,leaf=2` / `20` / **0.883** (0.75) |
| 5 (`12`, `9/3`) | `alpha=1.0` / `33` / **0.697** | `depth=None,leaf=1` / `33` / **0.733** | `a=1.0,thr=mean,leaf=1` / `17` / **0.899** (1.00) | `r=0.95,leaf=1` / `22` / **0.657** (1.00) |

*(See [human_verified_nested_cv_comparison.png](file:///E:/GNSS/reports/visualizations/human_verified_nested_cv_comparison.png) and [human_verified_nested_cv_feature_stability.png](file:///E:/GNSS/reports/visualizations/human_verified_nested_cv_feature_stability.png).)*

---

## 4. Feature-Selection Stability & Physical Meaningfulness (Outer Folds)

- **Outer-Fold Pairwise Jaccard Similarity:** Model C (`LogRegSel + RF`) = **`0.485`**; Model D (`CorrPruned + RF`) = **`0.779`**.
  - Note why Model D's Jaccard (`0.779`) exceeds Model C's (`0.485`): `SafeCorrelationPruner` is unsupervised and retains columns deterministically in schema order (`prec_sog_mps` first; `17–22` features across outer folds), whereas Model C updates standardized L2 coefficients under inner-tuned `alpha` and `threshold` (`17–19` features across outer folds).
- **Consistently Selected by Model C (`>= 4/5` outer folds, `11` features):** `prec_evpe_m`, `prec_pos_mode`, `path_dist_1s_m`, `path_dist_5s_m`, `cog_rate_1s_deg_s`, `cog_rate_3s_deg_s`, `cog_circ_std_10s_deg`, `sog_roll1s_mean_mps`, `sog_roll5s_mean_mps`, `sog_roll5s_std_mps`, `sog_roll10s_std_mps`.
- **Frequently Rejected by Model C (`<= 1/5` outer folds, `7` features):** `prec_vert_vel_mps`, `prec_ehpe_m`, `accel_3s_mps2`, `tortuosity_3s`, `stop_frac_10s`, `ehpe_roll5s_mean_m`, `ehpe_roll5s_max_m`.
- **Gini Importance Concentration inside Model C (RF):** Top 3 selected features account for **`23.3%`** of mean selected importance; Top 5 account for **`35.8%`**. No single feature monopolizes predictions, though speed-horizon (`prec_sog_mps`, `path_dist_5s_m`, `sog_roll1s/5s_mean_mps`) and speed-variability (`sog_roll5s/10s/30s_std_mps`) plus heading-dispersion (`cog_circ_std_10s_deg`, `cog_rate_1s/3s_deg_s`) features carry primary weight—physically matching freeway steady-speed/gentle-curvature kinematics versus stop-and-go / sharper-turn service roads (non-causal associations).

| Feature | C (`LogRegSel+RF`) Folds (`0–5`) | D (`CorrPruned+RF`) Folds (`0–5`) | C Mean RF Gini (when selected) |
|---|---:|---:|---:|
| `cog_circ_std_10s_deg` | 5 | 5 | 0.031 |
| `prec_evpe_m` | 4 | 5 | 0.034 |
| `prec_pos_mode` | 4 | 5 | 0.014 |
| `cog_rate_1s_deg_s` | 4 | 5 | 0.036 |
| `sog_roll5s_std_mps` | 4 | 5 | 0.036 |
| `sog_roll10s_std_mps` | 4 | 5 | 0.033 |
| `prec_sog_mps` | 3 | 5 | 0.088 |
| `sog_diff_1s_mps` | 3 | 5 | 0.038 |
| `jerk_1s_mps3` | 3 | 5 | 0.025 |
| `road_grade_5s_pct` | 3 | 5 | 0.035 |
| `sog_roll30s_std_mps` | 3 | 5 | 0.047 |
| `tortuosity_10s` | 2 | 5 | 0.027 |
| `sog_roll1s_std_mps` | 2 | 5 | 0.064 |
| `prec_ehpe_m` | 1 | 5 | 0.018 |
| `cog_rate_3s_deg_s` | 5 | 1 | 0.031 |
| `prec_vert_vel_mps` | 0 | 5 | — |
| `path_dist_1s_m` | 5 | 0 | 0.094 |
| `path_dist_5s_m` | 5 | 0 | 0.112 |
| `delta_alt_5s_m` | 2 | 2 | 0.075 |
| `cog_circ_std_5s_deg` | 2 | 2 | 0.023 |
| `sog_roll1s_mean_mps` | 4 | 0 | 0.081 |
| `sog_roll5s_mean_mps` | 4 | 0 | 0.120 |
| `stop_frac_10s` | 0 | 4 | — |
| `accel_1s_mps2` | 3 | 0 | 0.034 |
| `tortuosity_3s` | 0 | 3 | — |
| `sog_roll5s_min_mps` | 3 | 0 | 0.119 |
| `sog_roll5s_max_mps` | 3 | 0 | 0.093 |
| `sog_roll30s_mean_mps` | 2 | 1 | 0.072 |
| `accel_3s_mps2` | 0 | 2 | — |
| `delta_alt_1s_m` | 2 | 0 | 0.038 |
| `sog_roll10s_mean_mps` | 2 | 0 | 0.095 |
| `ehpe_roll5s_mean_m` | 0 | 2 | — |
| `ehpe_roll5s_max_m` | 0 | 2 | — |

---

## 5. Comparison Across Step 4 Baseline, Step 6 Reduced CV, Nested 5×3 CV, and Repeated Spatial Partitions

| Model | Step 4/6 Unnested (Primary Split) | Step 7 Primary Nested 5×3 | Step 7 Repeated Nested 5×3 (`5` Splits: Mean ± SD, Min–Max) | Fixed Step 6 (`10` Splits: Mean ± SD, Min–Max) |
|---|---:|---:|---|---|
| A. Original 33-feature Logistic Regression | **0.668** | **0.663** | **0.673** ± 0.028 (`0.629–0.698`) | 0.666 ± 0.021 (`0.639–0.692`) |
| B. Original 33-feature Random Forest | **0.707** | **0.707** | **0.734** ± 0.032 (`0.700–0.769`) | 0.734 ± 0.027 (`0.700–0.785`) |
| C. Logistic Regression-based Selection + RF | **0.780** | **0.780** | **0.729** ± 0.038 (`0.685–0.780`) | 0.750 ± 0.033 (`0.685–0.785`) |
| D. Correlation-Pruned Feature Set + RF | **0.707** | **0.698** | **0.683** ± 0.034 (`0.653–0.738`) | 0.663 ± 0.026 (`0.611–0.700`) |
| Meta-Selector (Inner-CV Choice Among A/B/C/D) | — *(Selected post-hoc = 0.780)* | **0.744** | **0.718** ± 0.030 (`0.685–0.764`) | — |

### Why Scores Differ & Final Assessment of `0.780` Macro F1
1. **Step 6 `0.780` Was Amplified by Single-Partition Luck & Post-Hoc Selection:** On the single deterministic `shuffle=False` split, `B_Orig33_RF` happened to score near the bottom of its partition range (`0.707`, vs. `10`-partition mean `0.734`), while fixed `C_LogRegSel_RF` hit near the top (`0.780`, vs. `10`-partition mean `0.750`).
2. **Inner-Loop Hyperparameter Selection & Variance on `n = 43–51`:** Selecting selector/RF hyperparameters inside `3`-fold inner CV (`13–22` validation rows per inner fold) leaves `C_LogRegSel_RF` at **`0.780`** on the primary split (same as Step 6), but across `5` independent nested spatial partitions `C_LogRegSel_RF` drops to **`0.729`** on average (`0.685–0.780`)—no higher than unpruned `33`-feature Random Forest (**`0.734`**).
3. **True Unbiased Model Selection (`Meta_ABCD`):** When choosing among `{A, B, C, D}` itself happens inside inner `3`-fold CV rather than post-hoc on Step 6 results, Macro F1 is **`0.744`** (primary) and averages **`0.718`** across repeated nested splits—slightly below fixed `B_Orig33_RF` due to small-sample selection variance.
4. **Conclusion:** **The Step 6 Macro F1 of `0.780` is NOT stably confirmed by rigorous nested and multi-partition validation.** Across independent corridor partitions, `33`-feature Random Forest (`0.734` mean nested Macro F1) and `LogRegSel + RF` (`0.729`) show a small mean gap (`Δ = 0.004`), while greedy correlation pruning (`D`) averages `0.683`, confirming that **sample size (`n = 60`, especially `21` `service_road` segments and high-speed boundary corridors) dominates variance**.
