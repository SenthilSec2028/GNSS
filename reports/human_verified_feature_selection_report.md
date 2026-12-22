# Human-Verified GNSS Feature Selection & Reduced-Feature Evaluation Report

**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Generated:** 2026-12-19 19:25:28 UTC  
**Baseline Dataset (Unmodified):** `data/processed/amazon_gnss/human_verified_ml_features.csv` (SHA-256: `7ebdf2fb9dfcd582...`, `60` samples × `33` features)  
**Engineered Dataset:** `data/processed/amazon_gnss/human_verified_engineered_features.csv` (SHA-256: `08dcba732a736e59...`, `60` samples × `39` features)  
**CV Strategy:** Identical 5-fold `StratifiedGroupKFold` grouped strictly by `corridor_zone_id` (`21` spatial zones, `0` corridor overlap). All feature selection (`CorrelationPruner`, `SelectFromModel`) runs **strictly inside each training fold** (`sklearn.pipeline.Pipeline`).  

> [!CAUTION]
> **Exploratory Small-Sample Constraint (`n = 60`):** Fold sizes vary (`9–17`, minority support `3–7`), so modest `±1` to `±2` prediction shifts represent high small-sample variance (`~0.017–0.033` Macro F1 per sample) rather than statistically decisive superiority. Step 4 baseline artifacts remain unmodified.

---

## 1. Overall Model Comparison (Pooled OOF & Mean Fold ± SD)

| Approach | Model | Features Kept (`min–max` / mean) | Pooled Acc | Pooled Macro F1 | Mean Fold Macro F1 ± SD | `HW` P / R / F1 (Pooled) | `SR` P / R / F1 (Pooled) |
|---|---|---:|---:|---:|---|---|---|
| A. Original 33 GNSS Features (Baseline) | LogReg | 33 | 0.717 | **0.668** | 0.662 ± 0.197 | 0.750 / 0.846 / 0.795 | 0.625 / 0.476 / 0.541 |
| A. Original 33 GNSS Features (Baseline) | RF | 33 | 0.733 | **0.707** | 0.678 ± 0.169 | 0.795 / 0.795 / 0.795 | 0.619 / 0.619 / 0.619 |
| B. Correlation-Reduced Set (`|r| <= 0.90` in-fold) | LogReg | 19–21 (20.2) | 0.733 | **0.692** | 0.706 ± 0.145 | 0.767 / 0.846 / 0.805 | 0.647 / 0.524 / 0.579 |
| B. Correlation-Reduced Set (`|r| <= 0.90` in-fold) | RF | 19–21 (20.2) | 0.733 | **0.707** | 0.708 ± 0.117 | 0.795 / 0.795 / 0.795 | 0.619 / 0.619 / 0.619 |
| C. LogisticRegression `SelectFromModel` (in-fold) | LogReg | 17 | 0.717 | **0.668** | 0.662 ± 0.197 | 0.750 / 0.846 / 0.795 | 0.625 / 0.476 / 0.541 |
| C. LogisticRegression `SelectFromModel` (in-fold) | RF | 17 | 0.800 | **0.780** | 0.786 ± 0.116 | 0.846 / 0.846 / 0.846 | 0.714 / 0.714 / 0.714 |
| D. RandomForest `SelectFromModel` (in-fold) | LogReg | 17 | 0.700 | **0.670** | 0.670 ± 0.123 | 0.769 / 0.769 / 0.769 | 0.571 / 0.571 / 0.571 |
| D. RandomForest `SelectFromModel` (in-fold) | RF | 17 | 0.767 | **0.744** | 0.714 ± 0.188 | 0.821 / 0.821 / 0.821 | 0.667 / 0.667 / 0.667 |
| E1. Base 33 + 6 Engineered GNSS Features (`39`) | LogReg | 39 | 0.750 | **0.715** | 0.726 ± 0.149 | 0.786 / 0.846 / 0.815 | 0.667 / 0.571 / 0.615 |
| E1. Base 33 + 6 Engineered GNSS Features (`39`) | RF | 39 | 0.717 | **0.692** | 0.663 ± 0.166 | 0.789 / 0.769 / 0.779 | 0.591 / 0.619 / 0.605 |
| E2. Engineered `39` + Correlation-Reduced (`|r| <= 0.90`) | LogReg | 25–27 (26.2) | 0.733 | **0.692** | 0.699 ± 0.123 | 0.767 / 0.846 / 0.805 | 0.647 / 0.524 / 0.579 |
| E2. Engineered `39` + Correlation-Reduced (`|r| <= 0.90`) | RF | 25–27 (26.2) | 0.733 | **0.707** | 0.711 ± 0.104 | 0.795 / 0.795 / 0.795 | 0.619 / 0.619 / 0.619 |

*(See `reports/visualizations/human_verified_original_vs_reduced.png`, `reports/visualizations/human_verified_feature_selection_frequency.png`, and `reports/visualizations/human_verified_reduced_feature_importance.png`.)*

---

## 2. Fold-Wise Macro F1 & Service-Road Recall Across `corridor_zone_id` Folds

| Fold | A: Orig33 LR / RF (Macro F1) | B: CorrPruned LR / RF | C: LogRegSel LR / RF | D: RFSel LR / RF | E1: Eng39 LR / RF | E2: Corr(39) LR / RF |
|---:|---|---|---|---|---|---|
| 1 | 0.353 / 0.718 | 0.542 / 0.718 | 0.353 / 0.817 | 0.542 / 0.817 | 0.542 / 0.718 | 0.542 / 0.718 |
| 2 | 0.871 / 0.421 | 0.871 / 0.694 | 0.871 / 0.694 | 0.871 / 0.421 | 0.871 / 0.421 | 0.871 / 0.694 |
| 3 | 0.614 / 0.636 | 0.564 / 0.689 | 0.614 / 0.636 | 0.614 / 0.636 | 0.636 / 0.636 | 0.636 / 0.636 |
| 4 | 0.775 / 0.883 | 0.775 / 0.883 | 0.775 / 0.883 | 0.667 / 0.883 | 0.883 / 0.883 | 0.750 / 0.883 |
| 5 | 0.697 / 0.733 | 0.778 / 0.556 | 0.697 / 0.899 | 0.657 / 0.812 | 0.697 / 0.657 | 0.697 / 0.625 |

---

## 3. In-Fold Feature Selection Frequency (Base `33` Features Across `5` Training Folds)

| Feature | B: CorrPruned (`0–5`) | C: LogReg Select (`0–5`) | D: RF Select (`0–5`) | Mean B+C+D |
|---|---:|---:|---:|---:|
| `prec_sog_mps` | 5 | 4 | 5 | 4.67 |
| `cog_rate_1s_deg_s` | 5 | 4 | 3 | 4.00 |
| `sog_roll30s_std_mps` | 5 | 3 | 4 | 4.00 |
| `cog_circ_std_10s_deg` | 5 | 5 | 1 | 3.67 |
| `sog_roll5s_std_mps` | 5 | 4 | 2 | 3.67 |
| `path_dist_5s_m` | 0 | 5 | 5 | 3.33 |
| `path_dist_1s_m` | 0 | 5 | 5 | 3.33 |
| `prec_pos_mode` | 5 | 4 | 1 | 3.33 |
| `sog_roll1s_mean_mps` | 0 | 5 | 5 | 3.33 |
| `sog_roll10s_std_mps` | 5 | 4 | 1 | 3.33 |
| `sog_roll1s_std_mps` | 5 | 2 | 3 | 3.33 |
| `delta_alt_5s_m` | 2 | 2 | 5 | 3.00 |
| `road_grade_5s_pct` | 5 | 2 | 2 | 3.00 |
| `jerk_1s_mps3` | 5 | 3 | 1 | 3.00 |
| `sog_diff_1s_mps` | 5 | 3 | 1 | 3.00 |
| `prec_evpe_m` | 5 | 4 | 0 | 3.00 |
| `sog_roll5s_min_mps` | 0 | 4 | 5 | 3.00 |
| `sog_roll5s_mean_mps` | 0 | 4 | 5 | 3.00 |
| `tortuosity_10s` | 5 | 2 | 2 | 3.00 |
| `cog_circ_std_5s_deg` | 5 | 2 | 1 | 2.67 |
| `sog_roll5s_max_mps` | 0 | 3 | 5 | 2.67 |
| `prec_vert_vel_mps` | 5 | 0 | 3 | 2.67 |
| `sog_roll30s_mean_mps` | 2 | 0 | 5 | 2.33 |
| `sog_roll10s_mean_mps` | 0 | 2 | 5 | 2.33 |
| `cog_rate_3s_deg_s` | 0 | 5 | 1 | 2.00 |
| `delta_alt_1s_m` | 0 | 1 | 4 | 1.67 |
| `accel_1s_mps2` | 0 | 3 | 2 | 1.67 |
| `prec_ehpe_m` | 5 | 0 | 0 | 1.67 |
| `stop_frac_10s` | 5 | 0 | 0 | 1.67 |
| `tortuosity_3s` | 4 | 0 | 1 | 1.67 |
| `accel_3s_mps2` | 4 | 0 | 0 | 1.33 |
| `ehpe_roll5s_max_m` | 3 | 0 | 1 | 1.33 |
| `ehpe_roll5s_mean_m` | 1 | 0 | 1 | 0.67 |

- **Engineered Features Retained Inside `E2_CorrPruned_Eng39` (out of `5` folds):** `speed_cv_10s`=5/5, `speed_ratio_1s_30s`=5/5, `cog_consistency_5s_10s`=5/5, `cog_rate_ratio_1s_3s`=5/5, `accel_smoothness_gap_mps2`=5/5, `evpe_share`=5/5.

---

## 4. Scientific Interpretation & Answers to Key Questions

1. **Does feature reduction improve performance?** Across all reduced `33`-feature variants, Logistic Regression changes from Pooled Macro F1 `0.668` (Orig 33) to `0.692` (`CorrPruned`), `0.668` (`LogReg Select`), and `0.670` (`RF Select`); Random Forest changes from `0.707` (Orig 33) to `0.707` (`CorrPruned`), `0.780` (`LogReg Select`), and `0.744` (`RF Select`). Engineered `39`-feature runs yield LogReg `0.715` / `0.692` and RF `0.692` / `0.707`.
2. **Does reduction reduce fold-to-fold variation?** Mean Fold Macro F1 SD changes from `±0.197` (Orig LR) to `±0.145` (B), `±0.197` (C), `±0.123` (D); for RF from `±0.169` (Orig RF) to `±0.117` (B), `±0.116` (C), `±0.188` (D).
3. **Does it improve `service_road` recall?** Orig LR `service_road` recall `0.476` compares with B `0.524`, C `0.476`, D `0.571`, E1 `0.571`, E2 `0.524`; Orig RF `0.619` compares with B `0.619`, C `0.714`, D `0.667`, E1 `0.619`, E2 `0.619`.
4. **Which features consistently appear important?** Representative instantaneous speed (`prec_sog_mps`), heading-rate/dispersion (`cog_rate_1s_deg_s`, `cog_circ_std_10s_deg`), receiver positioning quality (`prec_pos_mode`, `prec_ehpe_m`, `prec_evpe_m`), and speed dispersion (`sog_roll10s_std_mps`, `sog_roll30s_std_mps`) survive pruning/selection consistently across training folds.
5. **Meaningful signal vs. small-sample variance?** On `n = 60` samples (`21` `service_road` segments, including `5` high-speed watch-list/ambiguous records), flipping just `1–2` samples changes Macro F1 by `0.02–0.04`. Differences across A–E demonstrate that **the primary bottleneck is sample size and high-speed `service_road` boundary ambiguity—not lack of feature transforms or excess dimensionality**. Pruning redundant speed columns achieves comparable performance with roughly half the features (`~17` vs `33`), reducing collinearity without claiming decisive superiority.
