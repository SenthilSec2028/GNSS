# Final Model Selection Report (Step 12)

**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Generated:** 2026-12-20 13:50:22 UTC (runtime `230.8s`)  
**Frozen Training Set:** `60` human-verified Seattle road segments (`39` `highway`, `21` `service_road`) — **`0` unverified `200`-candidate predictions used**  
**Ensemble Architecture:** `5`-Model `Soft Raw Vote` (`LogisticRegression`, `RandomForest`, `ExtraTrees`, `HistGradientBoosting`, `GradientBoosting`; uncalibrated raw probability mean because small-sample Platt scaling degraded `LogReg` and increased ensemble Brier in Steps 10–11)  

> [!IMPORTANT]
> **Why Tag-Free Multi (`Set F`, `50` features) Is Selected as Primary (NOT Claimed Universally Superior):** Set F is **not** strictly highest on every split (`Set G` achieves higher `10`-repeat Macro F1 `0.766` vs. `0.741` and lower Brier `0.133` vs. `0.162`, with overlapping `95%` CIs). Set F is chosen as **primary** because it removes **all OSM `highway`-tag coupling** (preventing circular dependence on crowd-sourced road labels when a map-match is wrong) and removes the **non-causal batch-only count (`precision_anchor_count_1hz`)**, while achieving the highest strict `LOZO` Macro F1 (`0.780`) and highest `SERVICE_ROAD` recall on unseen corridors (`0.714`) and trajectories (`0.857`).

---

## 1. Final Model Hierarchy

| Role | Model Bundle | `#` Feats | Uses OSM `highway` Tags? | Real-Time Causal? | Artifact SHA-256 (prefix) |
|---|---|---:|---|---|---|
| **PRIMARY** | `Tag-Free Multi (Set F)` (`ml/models/seattle_final_tag_free_multi_set_f_v1.joblib`) | 50 | **No** | YES | `b02b3dbd67151aa0` |
| **SECONDARY** | `OSM-Assisted Multi (Set G)` (`ml/models/seattle_final_osm_assisted_set_g_v1.joblib`) | 60 | YES (neighbor tags) | YES | `d135abf6a75ee988` |
| **BASELINE** | `GNSS-Only (Set A)` (`ml/models/seattle_final_gnss_only_set_a_v1.joblib`) | 46 | **No** | YES | `f2da21092cb18869` |

---

## 2. Grouped Validation Results vs. Final In-Sample Training Sanity

### A. Out-of-Sample Grouped Validation (`n = 60`, `corridor_zone_id` / `trajectory_id` Held Out)

| Model | Primary 5-Fold Acc / **Macro F1** | `10`-Rep Mean **Macro F1 ± SD** (Brier) | **`LOZO` (`21` Zones)** Acc (`95%` CI) / **Macro F1** (`95%` Boot CI) | `LOZO` `SR` Rec / `HW` F1 / `SR` F1 | **`LOTO` (`4` Trajs)** Acc / Macro F1 / `SR` Rec |
|---|---|---|---|---|---|
| `GNSS-Only (Set A)` | 0.783 / **0.759** | **0.730 ± 0.045** (`0.164`) | 0.750 (`0.628–0.842`) / **0.728** (`0.561–0.870`) | 0.667 / 0.805 / 0.651 | 0.817 / 0.796 / 0.714 |
| `Tag-Free Multi (Set F)` | 0.817 / **0.791** | **0.741 ± 0.050** (`0.162`) | 0.800 (`0.682–0.882`) / **0.780** (`0.598–0.924`) | 0.714 / 0.846 / 0.714 | 0.867 / 0.856 / 0.857 |
| `OSM-Assisted Multi (Set G)` | 0.833 / **0.812** | **0.766 ± 0.039** (`0.133`) | 0.800 (`0.682–0.882`) / **0.769** (`0.588–0.933`) | 0.619 / 0.854 / 0.684 | 0.883 / 0.870 / 0.810 |

### B. Conservative Agreement Gate on `LOZO` (`>=4/5` Models Agree & `P(HW) >= 0.65` or `<= 0.35`)

| Model | Coverage (`n/60`) | Abstention Rate | Sel. Acc | Sel. Macro F1 | `SR` Sel P / R / E2E R | `HW` Sel P / R / E2E R | `2×3` Matrix `[SR, HW] × [SR, HW, UNC]` |
|---|---:|---:|---:|---:|---|---|---|
| `GNSS-Only (Set A)` | 83.3% (50/60) | 16.7% (10/60) | **0.820** | **0.802** | 0.81 / 0.68 / 0.62 | 0.82 / 0.90 / 0.72 | `SR=[13, 6, 2], HW=[3, 28, 8]` |
| `Tag-Free Multi (Set F)` | 80.0% (48/60) | 20.0% (12/60) | **0.833** | **0.812** | 0.80 / 0.71 / 0.57 | 0.85 / 0.90 / 0.72 | `SR=[12, 5, 4], HW=[3, 28, 8]` |
| `OSM-Assisted Multi (Set G)` | 88.3% (53/60) | 11.7% (7/60) | **0.868** | **0.840** | 0.80 / 0.75 / 0.57 | 0.89 / 0.92 / 0.87 | `SR=[12, 4, 5], HW=[3, 34, 2]` |

### C. Full `2×2` Confusion Matrices (`LOZO`, Unabstained Threshold `0.50`)

- **`GNSS-Only (Set A)`:** `[[TN_SR=14, FP_HW=7], [FN_SR=8, TP_HW=31]]` (Precision `SR`=0.636, `HW`=0.816)
- **`Tag-Free Multi (Set F)`:** `[[TN_SR=15, FP_HW=6], [FN_SR=6, TP_HW=33]]` (Precision `SR`=0.714, `HW`=0.846)
- **`OSM-Assisted Multi (Set G)`:** `[[TN_SR=13, FP_HW=8], [FN_SR=4, TP_HW=35]]` (Precision `SR`=0.765, `HW`=0.814)

### D. Final In-Sample Training Sanity Check *(NOT Validation / NOT Generalization Performance)*

> [!WARNING]
> The scores below are measured **on the exact 60 training rows** after refitting the frozen ensembles for deployment packaging. They exist solely to confirm that serialization/fitting succeeded without collapse — **NEVER cite these as model accuracy**.

| Model | In-Sample Acc *(Training Fit Only)* | In-Sample Macro F1 *(Training Fit Only)* | Train CM `[SR, HW]` |
|---|---:|---:|---|
| `GNSS-Only (Set A)` | 1.000 | 1.000 | `[[21, 0], [0, 39]]` |
| `Tag-Free Multi (Set F)` | 1.000 | 1.000 | `[[21, 0], [0, 39]]` |
| `OSM-Assisted Multi (Set G)` | 1.000 | 1.000 | `[[21, 0], [0, 39]]` |

*(See `reports/visualizations/final_model_comparison.png`.)*

---

## 3. Integrity & Preservation Check

- **Protected Prior Artifacts Verified Byte-Identical (SHA-256):** **`16 / 16` (`PASS`)**.
- **Zero unverified `200`-candidate rows** entered final model training.
- **Zero random row splits** used anywhere in validation.
- **Reproducibility Manifest:** `ml/models/seattle_final_models_manifest_v1.json`.
