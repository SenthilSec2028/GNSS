# Step 11 — Independent Validation, Data Leakage Audit & Reliability Assessment

**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Generated:** 2026-12-20 13:43:23 UTC (runtime `471.2s`)  
**Protected Prior Artifacts Verified Byte-Identical (SHA-256):** **`17 / 17`** (`PASS`)  

> [!IMPORTANT]
> **Headline Audit Verdict:** Track B (`62` features) contains **`0` direct leakage** (`0` reference GNSS, `0` human labels, `0` coords), **BUT** **`9` road-network features read OSM `highway` tags** (including `road_continuity_same_hw_ratio`, which reads the candidate way's **own** `highway` tag!) and **`1` feature (`precision_anchor_count_1hz`) is non-causal batch-only**. Removing ALL OSM `highway`-tag coupling (`F: Tag-Free Multi`, `50` features) drops `10`-repeat Macro F1 from **`0.763`** → **`0.741`** (versus GNSS-only **`0.730`**), proving that **most of Track B's lift over GNSS-only comes from OSM neighbor-tag topology and motorway proximity — not pure GNSS physics**.

---

## 1. Complete `62`-Feature Data Leakage Audit (Task 1)

- **Direct target leakage (`ref_*`, human/auto labels, coords, IDs):** **`0 / 62` (`PASS`)**
- **Indirect OSM `highway`-tag dependency:** **`9 / 62`** features (`conn_hw_neighbors`, `conn_local_neighbors`, `conn_hw_fraction`, `conn_local_fraction`, `road_continuity_same_hw_ratio`, `prox_min_mw_dist_m_cap200`, `prox_hw_ways_within_30m`, `prox_mw_parallel_int`, `prox_parallel_nonhw_within_15m_int`). Legitimate for an **OSM-assisted candidate-road classifier**, **but circular / fragile** if a GNSS point is map-matched onto the wrong parallel road (e.g., Green Lake `HRQ_0011/0017/0018`).
- **Self-tag coupling (`HIGH` indirect risk):** **`road_continuity_same_hw_ratio`** reads `my_hw` (the candidate's own OSM `highway` tag) to compute the fraction of neighbors sharing it.
- **Real-time causality violation:** **`precision_anchor_count_1hz`** (`1/62`) counts total `1 Hz` epochs on the road across the **entire trip** (past + future). Available only for **post-trip batch classification**, NOT real-time epoch-level inference.

### Flagged Non-GNSS Features (`16` Road-Network & Match-QC Columns; all `46` GNSS Features = `PASS / Low Risk`)

| Feature | Source Group | Direct Leakage | Uses OSM `highway` Tag? | Real-Time Causal? | Indirect Risk | Audit Note |
|---|---|---|---|---|---|---|
| `road_length_m` | OSM Road Geometry | PASS (No) | **No** | YES | `Low-Med` | Tag-free LineString length/sinuosity; depends on map-matched way boundary. |
| `way_sinuosity` | OSM Road Geometry | PASS (No) | **No** | YES | `Low-Med` | Tag-free LineString length/sinuosity; depends on map-matched way boundary. |
| `conn_total_neighbors` | OSM Endpoint Graph (Tag-Free) | PASS (No) | **No** | YES | `Low-Med` | Pure endpoint degree / density (no highway tags read); needs map match. |
| `conn_hw_neighbors` | OSM Neighbor Tags / Prox | PASS (No) | **YES** | YES | `Med-High` | Reads neighbor OSM `highway` tags; circular if map-matching picks wrong road. |
| `conn_local_neighbors` | OSM Neighbor Tags / Prox | PASS (No) | **YES** | YES | `Med-High` | Reads neighbor OSM `highway` tags; circular if map-matching picks wrong road. |
| `conn_hw_fraction` | OSM Neighbor Tags / Prox | PASS (No) | **YES** | YES | `Med-High` | Reads neighbor OSM `highway` tags; circular if map-matching picks wrong road. |
| `conn_local_fraction` | OSM Neighbor Tags / Prox | PASS (No) | **YES** | YES | `Med-High` | Reads neighbor OSM `highway` tags; circular if map-matching picks wrong road. |
| `junction_density_per_100m` | OSM Endpoint Graph (Tag-Free) | PASS (No) | **No** | YES | `Low-Med` | Pure endpoint degree / density (no highway tags read); needs map match. |
| `road_continuity_same_hw_ratio` | OSM Topology + Self Tag | PASS (No) | **YES** | YES | `HIGH` | Reads matched way's OWN OSM highway tag (`my_hw`); indirect prior coupling. |
| `prox_min_mw_dist_m_cap200` | OSM Neighbor Tags / Prox | PASS (No) | **YES** | YES | `Med-High` | Reads neighbor OSM `highway` tags; circular if map-matching picks wrong road. |
| `prox_hw_ways_within_30m` | OSM Neighbor Tags / Prox | PASS (No) | **YES** | YES | `Med-High` | Reads neighbor OSM `highway` tags; circular if map-matching picks wrong road. |
| `prox_mw_parallel_int` | OSM Neighbor Tags / Prox | PASS (No) | **YES** | YES | `Med-High` | Reads neighbor OSM `highway` tags; circular if map-matching picks wrong road. |
| `prox_parallel_nonhw_within_15m_int` | OSM Neighbor Tags / Prox | PASS (No) | **YES** | YES | `Med-High` | Reads neighbor OSM `highway` tags; circular if map-matching picks wrong road. |
| `precision_anchor_count_1hz` | Precision Match Continuity | PASS (No) | **No** | NO (Batch-only) | `MEDIUM` | Aggregates FULL-trajectory 1 Hz hits (includes future epochs); batch-only! |
| `prec_snap_dist_m` | Precision Match QC | PASS (No) | **No** | YES | `Low-Med` | Prediction-time matcher residual/confidence (no reference GNSS). |
| `prec_conf_score` | Precision Match QC | PASS (No) | **No** | YES | `Low-Med` | Prediction-time matcher residual/confidence (no reference GNSS). |

---

## 2. Controlled Feature Ablation (`Primary` + `10` Shuffled Grouped Splits, Task 2)

| Feature Set | `#` Feats | Primary Ens Macro F1 | **`10`-Rep RF Macro F1 ± SD** | **`10`-Rep 5-Model Ens Macro F1 ± SD** | `10`-Rep Ens `SR` Rec | `10`-Rep Ens Brier |
|---|---:|---:|---|---|---:|---:|
| A. GNSS-Only (46) | 46 | 0.759 | 0.735 ± 0.028 | **0.730 ± 0.045** | 0.633 | 0.164 |
| B. GNSS + Geom (48) | 48 | 0.753 | 0.755 ± 0.035 | **0.731 ± 0.045** | 0.619 | 0.168 |
| C. GNSS + Topo (53) | 53 | 0.812 | 0.775 ± 0.025 | **0.767 ± 0.046** | 0.619 | 0.137 |
| D. GNSS + Prox (50) | 50 | 0.812 | 0.774 ± 0.030 | **0.756 ± 0.034** | 0.571 | 0.146 |
| E. Full Track B (62) | 62 | 0.812 | 0.772 ± 0.037 | **0.763 ± 0.041** | 0.595 | 0.134 |
| F. Tag-Free Multi (50) | 50 | 0.791 | 0.754 ± 0.043 | **0.741 ± 0.050** | 0.633 | 0.162 |
| G. Track B -2 Risky (60) | 60 | 0.812 | 0.773 ± 0.033 | **0.766 ± 0.039** | 0.595 | 0.133 |

- **Key Ablation Findings:**
  1. Removing the 2 highest-risk features (`G: Track B -2 Risky`) keeps Macro F1 virtually unchanged (**`0.766 ± 0.039`** vs. Full Track B **`0.763 ± 0.041`**) — confirming `road_continuity_same_hw_ratio` and `precision_anchor_count_1hz` are NOT driving the gain.
  2. **Pure tag-free geometry/degree (`B` / `F`)** gives modest or flat movement over GNSS-only (**`0.741`** vs **`0.730`**), whereas **neighbor-tag Topology (`C`) and Motorway Proximity (`D`)** supply almost the entire boost toward **`0.763`**.

*(See `reports/visualizations/step11_feature_ablation.png`.)*

---

## 3. Spatial & Trajectory Generalization + 95% Confidence Intervals (Task 3)

### Leave-One-Corridor-Zone-Out (`LOZO`, `21` Zones) & Leave-One-Trajectory-Out (`LOTO`, `4` Trajectories)

| Feature Set | `LOZO` Acc (`95%` Wilson CI) | `LOZO` Macro F1 (`95%` Cluster Boot CI) | `LOZO` `SR` Rec | `LOTO` Acc (`95%` Wilson CI) | `LOTO` Macro F1 | `LOTO` `SR` Rec |
|---|---|---|---|---:|---:|---:|
| A. GNSS-Only (`46`) | 0.750 (`0.628–0.842`) | **0.728** (`0.561–0.870`) | 0.667 | 0.817 (`0.701–0.894`) | **0.796** | 0.714 |
| F. Tag-Free Multi (`50`) | 0.800 (`0.682–0.882`) | **0.780** (`0.598–0.924`) | 0.714 | 0.867 (`0.758–0.931`) | **0.856** | 0.857 |
| E. Full Track B (`62`) | 0.800 (`0.682–0.882`) | **0.769** (`0.588–0.933`) | 0.619 | 0.883 (`0.778–0.942`) | **0.870** | 0.810 |

### Trajectory-by-Trajectory Performance (`LOTO`, Entire Trajectory Held Out)

| Trajectory | `n` (`HW / SR`) | `A` GNSS-Only Acc | `F` Tag-Free Acc | **`E` Full Track B Acc** | `E` Macro F1 | `E` `SR` Recall |
|---|---:|---:|---:|---:|---:|---:|
| `trajectory_01` | 18 (`13 / 5`) | 0.889 | 0.944 | **0.833** | 0.804 | 0.800 |
| `trajectory_02` | 13 (`7 / 6`) | 0.846 | 0.846 | **0.923** | 0.921 | 0.833 |
| `trajectory_03` | 12 (`9 / 3`) | 0.750 | 0.750 | **0.833** | 0.778 | 0.667 |
| `trajectory_04` | 17 (`10 / 7`) | 0.765 | 0.882 | **0.941** | 0.938 | 0.857 |

### Individual Corridor-Zone Performance (`LOZO`, Full Track B `5`-Model Soft Raw Ensemble)

| `corridor_zone_id` | `n` (`HW / SR`) | Correct / Errors | Zone Accuracy |
|---|---:|---:|---:|
| `UTM10N_1500M_E366_N3515` | 4 (`1 / 3`) | 1 / **3** ⚠️ | 0.250 |
| `UTM10N_1500M_E366_N3516` | 5 (`3 / 2`) | 4 / **1** | 0.800 |
| `UTM10N_1500M_E367_N3514` | 5 (`5 / 0`) | 5 / **0** | 1.000 |
| `UTM10N_1500M_E367_N3517` | 3 (`3 / 0`) | 3 / **0** | 1.000 |
| `UTM10N_1500M_E367_N3518` | 3 (`3 / 0`) | 3 / **0** | 1.000 |
| `UTM10N_1500M_E367_N3519` | 2 (`1 / 1`) | 1 / **1** | 0.500 |
| `UTM10N_1500M_E367_N3520` | 8 (`4 / 4`) | 3 / **5** ⚠️ | 0.375 |
| `UTM10N_1500M_E368_N3513` | 1 (`1 / 0`) | 1 / **0** | 1.000 |
| `UTM10N_1500M_E368_N3520` | 3 (`0 / 3`) | 3 / **0** | 1.000 |
| `UTM10N_1500M_E368_N3522` | 2 (`0 / 2`) | 2 / **0** | 1.000 |
| `UTM10N_1500M_E369_N3513` | 1 (`1 / 0`) | 1 / **0** | 1.000 |
| `UTM10N_1500M_E369_N3526` | 1 (`1 / 0`) | 0 / **1** | 0.000 |
| `UTM10N_1500M_E370_N3513` | 3 (`3 / 0`) | 3 / **0** | 1.000 |
| `UTM10N_1500M_E371_N3513` | 3 (`3 / 0`) | 3 / **0** | 1.000 |
| `UTM10N_1500M_E371_N3514` | 2 (`2 / 0`) | 2 / **0** | 1.000 |
| `UTM10N_1500M_E372_N3513` | 3 (`2 / 1`) | 2 / **1** | 0.667 |
| `UTM10N_1500M_E373_N3513` | 3 (`3 / 0`) | 3 / **0** | 1.000 |
| `UTM10N_1500M_E373_N3515` | 3 (`0 / 3`) | 3 / **0** | 1.000 |
| `UTM10N_1500M_E373_N3516` | 1 (`0 / 1`) | 1 / **0** | 1.000 |
| `UTM10N_1500M_E373_N3517` | 1 (`0 / 1`) | 1 / **0** | 1.000 |
| `UTM10N_1500M_E374_N3513` | 3 (`3 / 0`) | 3 / **0** | 1.000 |

*(See `reports/visualizations/step11_generalization.png`.)*

---

## 4. Conservative Ensemble Audit & Class-Orientation Correction (Task 4)

- **Reproduced Step 10 Metrics (`PASS`):** Coverage = **`78.3%`** (`47/60`, Wilson 95% CI `66.4%–86.9%`), Abstention = **`21.7%`** (`13/60`), Selective Accuracy = **`87.2%`** (`41/47`, Wilson 95% CI `74.8%–94.0%`), Selective Macro F1 = **`0.809`**.

**Full `2×3` Confusion Matrix (Rows = True Human Class, Cols = Predicted Class):**
| True \ Predicted | `SERVICE_ROAD` (`0`) | `HIGHWAY` (`1`) | `UNCERTAIN` (`Abstain`) |
|---|---:|---:|---:|
| **`SERVICE_ROAD`** (`21`) | **TN = 7** | FP = 6 | 8 |
| **`HIGHWAY`** (`39`) | FN = 0 | **TP = 34** | 5 |

| Class | Selective Precision (`95%` Wilson CI) | Selective Recall (`95%` Wilson CI) | Selective F1 | **End-to-End Recall (`n=60`, incl. Abstain)** |
|---|---|---|---|---:|
| **`SERVICE_ROAD` (`0`)** | **`7/7 = 100.0%`** (`64.6%–100.0%`) | `7/13 = 53.8%` (`29.1%–76.8%`) | `0.700` | **`7/21 = 33.3%`** |
| **`HIGHWAY` (`1`)** | `34/40 = 85.0%` (`70.9%–92.9%`) | **`34/34 = 100.0%`** (`89.8%–100.0%`) | `0.919` | **`34/39 = 87.2%`** |

> [!WARNING]
> **Explicit Orientation Correction:** The Step 10 chat summary loosely wrote `34/34 HIGHWAY precision`. The matrix proves the true orientation: **`34/34` (`100.0%`) is `HIGHWAY` selective recall** (zero true highways predicted as `SERVICE_ROAD`), **`7/7` (`100.0%`) is `SERVICE_ROAD` selective precision**, and `HIGHWAY` selective precision is **`34/40` (`85.0%`)** because `6` high-speed/ramp `SERVICE_ROAD` cases were predicted `HIGHWAY`. End-to-end `SERVICE_ROAD` recall is **`33.3%`** (`7/21`), meaning the conservative rule avoids false `SERVICE_ROAD` calls by leaving `8` uncertain and misclassifying `6`.

---

## 5. Audit of All `200` Final Predictions (`seattle_advanced_predictions_v1.csv`, Task 5)

| Audit Check | Result |
|---|---:|
| Total rows (`200` expected) | **`200` (`PASS`)** |
| Unique `queue_id` / unique `matched_osm_id` | **`200` / `200` (`PASS`)** |
| Exact ID match with `seattle_additional_human_review_queue_v1.csv` | **`True` (`PASS`)** |
| Overlap with `v1` `120` reviewed OSM IDs | **`0` (`PASS`)** |
| Missing required prediction/confidence/evidence fields | **`0` (`PASS`)** |
| Model agreement count recomputation mismatches | **`0` (`PASS`)** |
| Final `predicted_class` recomputation mismatches | **`0` (`PASS`)** |
| `confidence_level` recomputation mismatches | **`0` (`PASS`)** |
| Forced binary violations (low-conf / WS-disagree) | **`0` (`PASS`)** |
| `URBAN_ARTERIAL_OR_COLLECTOR` leaked into `SERVICE_ROAD` | **`0` (`PASS`)** |
| `WS2 = UNCERTAIN` forced to binary `HW`/`SR` | **`0` (`PASS`)** |
| Top-10 informative flags (`count` / all `UNCERTAIN`) | **`10` / `True` (`PASS`)** |
| Breakdown of `11` `SERVICE_ROAD` calls | `{'low_speed_residential_access': 8, 'parallel_frontage(32m)': 1, 'parallel_frontage(3m)': 1, 'parallel_frontage(48m)': 1}` |

---

## 6. Final Reliability Recommendation & Demonstration Readiness (Task 6)

- **Most Reliable Model:** **`RandomForest` / `ExtraTrees` (and the `5`-Model `Soft Raw Vote` Ensemble)** on **Set G (`Track B` minus `road_continuity_same_hw_ratio` & `precision_anchor_count_1hz`)** for OSM-assisted batch classification (`0.766 ± 0.039` 10-repeat Macro F1), and **`RandomForest` / `ExtraTrees` on Track A (`46` GNSS-only)** when independent, map-tag-free inference is required (`0.730 ± 0.045` 10-repeat Macro F1). Avoid single-fold Platt calibration on tiny `n = 60` (`LogisticRegression` Track A degraded from `0.730` → `0.531`).
- **Most Useful Feature Groups:** (1) **Neighbor-tag topology & motorway proximity** (`C`, `D` — highest lift, but carries **OSM-tag & map-match circularity**), (2) **GNSS speed & 5–30 s kinematics** (`A` — pure physical signal, zero map-tag dependency), (3) **Tag-free geometry** (`B`, `F` — minor lift).
- **Remaining Weaknesses:** Tiny human-verified sample (`n = 60`, wide `95%` Macro F1 CI ~`±0.10–0.15`), **`33.3%` end-to-end `SERVICE_ROAD` recall** under the conservative gate, **zero unreviewed `highway=service` roads** left in the 4 Seattle trajectories, and **concentrated boundary errors** at Green Lake (`E367_N3520`) and I-5 ramps (`E366_N3515`).
- **Suitable for Academic / Prototype Demonstration?** **YES — with explicit caveats.** It cleanly demonstrates an end-to-end, leakage-audited, uncertainty-aware GNSS + OSM-network prototype that abstains conservatively rather than guessing. **NOT suitable for claiming production accuracy or standalone GNSS-only generalization.**
- **Evidence Required Before Claiming Real-World Generalization:** (1) New driving trajectories covering **50–100+ verified true frontage/service roads** (distinct `highway=service` corridors outside Seattle I-5/I-90), (2) **multi-city / external-region holdout** testing (never evaluated on Seattle alone), (3) independent resolution of the **6 high-speed ramp/Green Lake boundary discrepancies** (`HRQ_0011/0017/0018/0044/0048/0073/0111`), and (4) evaluating an **OSM-tag-free GNSS classifier** separately from an **OSM-assisted map-matching reranker**.
