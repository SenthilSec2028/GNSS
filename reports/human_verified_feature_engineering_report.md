# Human-Verified GNSS Feature Correlation & Engineering Report

**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Generated:** 2026-12-19 19:24:20 UTC  
**Source ML Dataset (Unmodified):** `data/processed/amazon_gnss/human_verified_ml_features.csv` (SHA-256: `7ebdf2fb9dfcd582...`, `60` samples × `33` features)  
**Engineered Output CSV:** `data/processed/amazon_gnss/human_verified_engineered_features.csv` (`60` rows × `47` cols = `6` IDs + `2` targets + `33` base + `6` engineered GNSS features)  
**Correlation Visualization:** `reports/visualizations/human_verified_feature_correlation.png`  

---

## 1. Semantic Grouping of the 33 Baseline GNSS Features

| Category | Count | Feature Columns |
|---|---:|---|
| 1. Speed and velocity | 9 | `prec_sog_mps`, `prec_vert_vel_mps`, `sog_diff_1s_mps`, `sog_roll1s_mean_mps`, `sog_roll5s_mean_mps`, `sog_roll5s_min_mps`, `sog_roll5s_max_mps`, `sog_roll10s_mean_mps`, `sog_roll30s_mean_mps` |
| 2. Path distance and movement | 7 | `path_dist_1s_m`, `path_dist_5s_m`, `delta_alt_1s_m`, `delta_alt_5s_m`, `road_grade_5s_pct`, `tortuosity_3s`, `tortuosity_10s` |
| 3. Heading and direction | 4 | `cog_rate_1s_deg_s`, `cog_rate_3s_deg_s`, `cog_circ_std_5s_deg`, `cog_circ_std_10s_deg` |
| 4. Acceleration and dynamics | 7 | `accel_1s_mps2`, `accel_3s_mps2`, `jerk_1s_mps3`, `sog_roll1s_std_mps`, `sog_roll5s_std_mps`, `sog_roll10s_std_mps`, `sog_roll30s_std_mps` |
| 5. GNSS position uncertainty | 5 | `prec_ehpe_m`, `prec_evpe_m`, `prec_pos_mode`, `ehpe_roll5s_mean_m`, `ehpe_roll5s_max_m` |
| 6. Other movement characteristics | 1 | `stop_frac_10s` |

---

## 2. Correlation Analysis (`|r| > 0.90` & Redundancy Assessment)

- **Pearson Pairs (`|r| > 0.90`):** **`45`** pairs across `528` total feature pairs.
- **Spearman Pairs (`|rho| > 0.90`):** **`46`** pairs across `528` total feature pairs.

### Key Redundancy Clusters & Why Blind Deletion Is Avoided
1. **Exact Mathematical Identity (`sog_diff_1s_mps <-> accel_1s_mps2`, `r = 1.0000`):** Because precision GNSS updates uniformly at `10 Hz` (`10` steps = `1.000 s`), `accel_1s_mps2 = sog_diff_1s_mps / 1.000` is an exact duplicate.
2. **Speed & Path-Distance Cluster (`9` features, `36` pairs `r = 0.908–0.9996`):** `prec_sog_mps`, `sog_roll1s/5s/10s/30s_mean_mps`, `sog_roll5s_min/max_mps`, `path_dist_1s_m`, and `path_dist_5s_m` (`sog_roll5s_mean_mps <-> path_dist_5s_m`: `r = 0.9996`). At `1 s` and `5 s`, Haversine path distance approximates speed × time, so all 9 move tightly together. However, we do **not** drop every correlated horizon blindly because `sog_roll30s_mean_mps` (`r = 0.908` vs `prec_sog_mps`) diverges on ramp merges/exits.
3. **Vertical Dynamics (`prec_vert_vel_mps`, `delta_alt_1s_m`, `delta_alt_5s_m`, `r = 0.910–0.963`):** Multi-horizon altitude changes integrate vertical velocity, though `delta_alt_5s_m` smooths instantaneous vertical noise on highway bridges/ramps.
4. **Heading Rate & Short Tortuosity (`cog_rate_1s_deg_s`, `cog_rate_3s_deg_s`, `cog_circ_std_5s_deg`, `tortuosity_3s`, `r = 0.922–0.965`):** Curved ramps increase both heading dispersion and path tortuosity; keeping at least one heading-rate and one longer `10 s` dispersion measure preserves curve geometry.
5. **GNSS Position Uncertainty (`prec_ehpe_m`, `ehpe_roll5s_mean_m`, `ehpe_roll5s_max_m`, `r = 0.903–0.953`):** Instantaneous and rolling 5 s EHPE co-vary smoothly except during sudden single-epoch multipath spikes (`ehpe_roll5s_max_m`).

### All `45` Feature Pairs with Pearson `|r| > 0.90`

| Rank | Feature A | Feature B | Pearson `r` | Spearman `rho` |
|---:|---|---|---:|---:|
| 1 | `sog_diff_1s_mps` | `accel_1s_mps2` | 1.0000 | 1.0000 |
| 2 | `path_dist_5s_m` | `sog_roll5s_mean_mps` | 0.9996 | 0.9981 |
| 3 | `path_dist_1s_m` | `sog_roll1s_mean_mps` | 0.9995 | 0.9989 |
| 4 | `prec_sog_mps` | `sog_roll1s_mean_mps` | 0.9994 | 0.9990 |
| 5 | `prec_sog_mps` | `path_dist_1s_m` | 0.9988 | 0.9982 |
| 6 | `sog_roll5s_mean_mps` | `sog_roll5s_min_mps` | 0.9975 | 0.9978 |
| 7 | `path_dist_5s_m` | `sog_roll5s_min_mps` | 0.9969 | 0.9959 |
| 8 | `sog_roll5s_mean_mps` | `sog_roll5s_max_mps` | 0.9964 | 0.9956 |
| 9 | `path_dist_5s_m` | `sog_roll5s_max_mps` | 0.9960 | 0.9938 |
| 10 | `sog_roll1s_mean_mps` | `sog_roll5s_mean_mps` | 0.9946 | 0.9949 |
| 11 | `path_dist_1s_m` | `sog_roll5s_mean_mps` | 0.9943 | 0.9945 |
| 12 | `sog_roll1s_mean_mps` | `sog_roll5s_min_mps` | 0.9941 | 0.9958 |
| 13 | `path_dist_5s_m` | `sog_roll1s_mean_mps` | 0.9941 | 0.9938 |
| 14 | `path_dist_1s_m` | `path_dist_5s_m` | 0.9937 | 0.9931 |
| 15 | `sog_roll5s_max_mps` | `sog_roll10s_mean_mps` | 0.9937 | 0.9955 |
| 16 | `path_dist_1s_m` | `sog_roll5s_min_mps` | 0.9935 | 0.9952 |
| 17 | `sog_roll5s_mean_mps` | `sog_roll10s_mean_mps` | 0.9928 | 0.9929 |
| 18 | `path_dist_5s_m` | `sog_roll10s_mean_mps` | 0.9924 | 0.9904 |
| 19 | `prec_sog_mps` | `sog_roll5s_min_mps` | 0.9919 | 0.9941 |
| 20 | `prec_sog_mps` | `sog_roll5s_mean_mps` | 0.9916 | 0.9927 |
| 21 | `prec_sog_mps` | `path_dist_5s_m` | 0.9910 | 0.9912 |
| 22 | `sog_roll1s_mean_mps` | `sog_roll5s_max_mps` | 0.9906 | 0.9904 |
| 23 | `path_dist_1s_m` | `sog_roll5s_max_mps` | 0.9902 | 0.9896 |
| 24 | `sog_roll5s_min_mps` | `sog_roll5s_max_mps` | 0.9899 | 0.9919 |
| 25 | `sog_roll5s_min_mps` | `sog_roll10s_mean_mps` | 0.9896 | 0.9902 |
| 26 | `prec_sog_mps` | `sog_roll5s_max_mps` | 0.9881 | 0.9885 |
| 27 | `sog_roll1s_mean_mps` | `sog_roll10s_mean_mps` | 0.9806 | 0.9842 |
| 28 | `path_dist_1s_m` | `sog_roll10s_mean_mps` | 0.9798 | 0.9833 |
| 29 | `prec_sog_mps` | `sog_roll10s_mean_mps` | 0.9769 | 0.9818 |
| 30 | `cog_rate_3s_deg_s` | `cog_circ_std_5s_deg` | 0.9649 | 0.8919 |
| 31 | `prec_vert_vel_mps` | `delta_alt_1s_m` | 0.9632 | 0.9551 |
| 32 | `sog_roll10s_mean_mps` | `sog_roll30s_mean_mps` | 0.9584 | 0.9530 |
| 33 | `delta_alt_1s_m` | `delta_alt_5s_m` | 0.9555 | 0.9388 |
| 34 | `ehpe_roll5s_mean_m` | `ehpe_roll5s_max_m` | 0.9533 | 0.9830 |
| 35 | `sog_roll5s_max_mps` | `sog_roll30s_mean_mps` | 0.9376 | 0.9391 |
| 36 | `sog_roll5s_mean_mps` | `sog_roll30s_mean_mps` | 0.9301 | 0.9302 |
| 37 | `path_dist_5s_m` | `sog_roll30s_mean_mps` | 0.9293 | 0.9264 |
| 38 | `cog_rate_1s_deg_s` | `cog_rate_3s_deg_s` | 0.9290 | 0.8220 |
| 39 | `sog_roll5s_min_mps` | `sog_roll30s_mean_mps` | 0.9271 | 0.9277 |
| 40 | `cog_rate_3s_deg_s` | `tortuosity_3s` | 0.9216 | 0.8190 |
| 41 | `sog_roll1s_mean_mps` | `sog_roll30s_mean_mps` | 0.9125 | 0.9149 |
| 42 | `prec_vert_vel_mps` | `delta_alt_5s_m` | 0.9097 | 0.8793 |
| 43 | `path_dist_1s_m` | `sog_roll30s_mean_mps` | 0.9094 | 0.9111 |
| 44 | `prec_sog_mps` | `sog_roll30s_mean_mps` | 0.9082 | 0.9103 |
| 45 | `prec_ehpe_m` | `ehpe_roll5s_mean_m` | 0.9030 | 0.9240 |

---

## 3. Engineered GNSS Features (6 Added, 3 Redundant Candidates Rejected)

All engineered features use strictly inference-available precision GNSS columns (`0` OSM tags, `0` coordinates, `0` reference GNSS, `0` targets).

| Feature | Formula | Missing (`n=60`) | Min / Median / Max | Max `|r|` vs 33 Base | Justification |
|---|---|---:|---|---:|---|
| `speed_cv_10s` | `sog_roll10s_std_mps / max(sog_roll10s_mean_mps, 0.5)` | 0 | 0.002 / 0.026 / 1.094 | 0.790 (`stop_frac_10s`) | Dimensionless 10 s speed variability (coefficient of variation) decoupling speed jitter from cruising speed level. |
| `speed_ratio_1s_30s` | `sog_roll1s_mean_mps / max(sog_roll30s_mean_mps, 0.5)` | 0 | 0.332 / 1.011 / 2.528 | 0.563 (`sog_roll30s_std_mps`) | Short-vs-long speed contrast identifying recent acceleration merges (> 1) vs. deceleration exits (< 1) vs. steady cruise (~ 1). |
| `cog_consistency_5s_10s` | `cog_circ_std_5s_deg / (cog_circ_std_10s_deg + 0.5)` | 1 | 0.028 / 0.489 / 1.118 | 0.544 (`cog_rate_1s_deg_s`) | Ratio of short (5 s) to medium (10 s) circular heading dispersion separating sharp brief turns from sustained ramps. |
| `cog_rate_ratio_1s_3s` | `cog_rate_1s_deg_s / (cog_rate_3s_deg_s + 0.5)` | 1 | 0.008 / 0.682 / 3.818 | 0.432 (`prec_sog_mps`) | Turning-rate sharpness ratio comparing instantaneous 1 s angular change rate against 3 s sustained turning rate. |
| `accel_smoothness_gap_mps2` | `abs(accel_1s_mps2 - accel_3s_mps2)` | 0 | 0.000 / 0.130 / 1.347 | 0.683 (`sog_roll1s_std_mps`) | Movement smoothness / oscillation measure quantifying divergence between 1 s and 3 s longitudinal accelerations. |
| `evpe_share` | `prec_evpe_m / max(prec_ehpe_m + prec_evpe_m, 0.05)` | 0 | 0.135 / 0.583 / 0.771 | 0.736 (`prec_ehpe_m`) | Bounded vertical uncertainty fraction distinguishing horizontal urban-canyon multipath dominance from balanced geometry. |

### Tested & Rejected Redundant Engineered Candidates
- `speed_range_ratio_5s` (`(max - min) / mean`): rejected because `max |r| = 0.934` with `stop_frac_10s`.
- `ehpe_evpe_ratio` (`prec_ehpe_m / max(prec_evpe_m, 0.05)`): rejected because `max |r| = 0.917` with `prec_ehpe_m` (replaced with bounded `evpe_share`, `max |r| = 0.736`).
- `curvature_1s_deg_per_m` (`cog_rate_1s / max(path_dist_1s, 1.0)`): rejected because `max |r| = 0.913` with `tortuosity_3s` (replaced with dimensionless `cog_rate_ratio_1s_3s`, `max |r| = 0.432`).
