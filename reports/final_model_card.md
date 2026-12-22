# Final Model Card — Seattle GNSS Road-Class Classifier Prototype (v1)

**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Version:** `1.0.0` (Frozen in Step 12, `2026-12-20`)  
**Environment:** Python `3.12.10` · scikit-learn `1.10.0` · NumPy `2.5.5` · Pandas `3.1.1`

---

## 1. Model Details

| Role | Frozen Artifact | Features | OSM `highway` Tags? | Real-Time Causal? | SHA-256 |
|---|---|---:|---|---|---|
| **PRIMARY** | `ml/models/seattle_final_tag_free_multi_set_f_v1.joblib` (`360,490 B`) | `50` (`46` GNSS + `4` tag-free geom/degree) | **No** | **Yes** | `b02b3dbd67151aa0cdaec1476ada0238f095345530972748564a4a8dd2e0300a` |
| **SECONDARY** | `ml/models/seattle_final_osm_assisted_set_g_v1.joblib` (`328,524 B`) | `60` (Track B minus `road_continuity_same_hw_ratio` & `precision_anchor_count_1hz`) | Yes *(neighbor tags)* | **Yes** | `d135abf6a75ee9883e790d3cd98ae07398a9223a2b7fa90e085149e40529d210` |
| **BASELINE** | `ml/models/seattle_final_gnss_only_set_a_v1.joblib` (`359,649 B`) | `46` (pure precision GNSS) | **No** | **Yes** | `f2da21092cb18869836da267ad3b5d667865b3d70b999c5e952ee307f3fe144b` |

- **Ensemble Architecture:** Equal-weight `5`-model `Soft Raw Vote` averaging raw predicted probabilities across `LogisticRegression`, `RandomForestClassifier` (`300` trees, `min_samples_leaf=2`), `ExtraTreesClassifier` (`300` trees, `min_samples_leaf=2`), `HistGradientBoostingClassifier` (`max_depth=4`, `min_samples_leaf=8`), and balanced sample-weighted `GradientBoostingClassifier` (`120` trees, `max_depth=3`, `min_samples_leaf=5`).
- **Imputation & Scaling:** `SimpleImputer(strategy="median")` + `VarianceThreshold(0.0)` inside every pipeline; `StandardScaler` applied exclusively before `LogisticRegression`.
- **Conservative Decision Policy:** `HIGHWAY` iff `>= 4/5` models vote `HIGHWAY` and mean `P(HIGHWAY) >= 0.65`; `SERVICE_ROAD` iff `>= 4/5` vote `SERVICE_ROAD` and mean `P(HIGHWAY) <= 0.35`; else `UNCERTAIN`. Optional road-context gating separates `URBAN_ARTERIAL_OR_COLLECTOR` before binary assignment.

---

## 2. Intended Use & Out-of-Scope Uses

- **Intended Use:** Academic research and prototype demonstration of leakage-audited, uncertainty-aware highway vs. service-road classification from Amazon Precision GNSS trajectories and optional OpenStreetMap geometry.
- **Out-of-Scope Uses:** **Not** approved for safety-critical navigation, autonomous driving, production map-matching deployment, or unverified labeling of urban surface arterials without an explicit third-class detector (`URBAN_ARTERIAL_OR_COLLECTOR`).

---

## 3. Training Data & Provenance

- **Training Set:** Exactly **`60` human-verified Seattle road segments** (`39` `highway=1`, `21` `service_road=0`) from:
  - `data/processed/amazon_gnss/human_verified_ml_features.csv` (SHA-256: `7ebdf2fb9dfcd582c99cda8704ebf2edd49c61640937b3070a69b27271a89f59`)
  - `data/labels/seattle/seattle_human_review_decisions_v1.csv` (SHA-256: `e96bcb567461ed62e170830716b15414b1013afc2fd37003b80e9953aa872806`)
- **Excluded Data:** `48` `ambiguous` and `12` `excluded` v1 segments are excluded from binary training. **`0`** of the `200` unreviewed weak-supervision candidates entered model training.
- **Zero Forbidden Inputs:** Verified zero reference GNSS (`ref_*`), coordinates (`lat_deg`, `lon_deg`), human/auto/prior labels, or identifiers (`queue_id`, `matched_osm_id`, `corridor_zone_id`, `trajectory_id`, `gps_week`, `gps_tow_sec`).

---

## 4. Validation Performance *(Out-of-Sample Grouped CV — NOT Training Accuracy)*

| Model | Primary `5`-Fold Macro F1 | `10`-Rep Mean Macro F1 ± SD | `LOZO` (`21` Zones) Macro F1 (`95%` Boot CI) | `LOZO` Conservative Cov / Sel. Acc / Sel. Macro F1 | `LOTO` (`4` Trajs) Macro F1 |
|---|---:|---|---:|---|---:|
| **`Tag-Free Multi (Set F)`** *(Primary)* | `0.791` | `0.741 ± 0.050` | **`0.780`** (`0.598–0.924`) | `80.0%` (`48/60`) / **`0.833`** / **`0.812`** | `0.856` |
| `OSM-Assisted Multi (Set G)` *(Secondary)* | `0.812` | **`0.766 ± 0.039`** | `0.769` (`0.588–0.933`) | `88.3%` (`53/60`) / `0.868` / `0.840` | `0.870` |
| `GNSS-Only (Set A)` *(Baseline)* | `0.759` | `0.730 ± 0.045` | `0.728` (`0.561–0.870`) | `83.3%` (`50/60`) / `0.820` / `0.802` | `0.796` |

*(In-sample training sanity on the 60 training rows is `1.000` for all 3 bundles and MUST NEVER be cited as validation accuracy.)*

---

## 5. Limitations, Risks & Ethical / Operational Considerations

1. **Small Human-Verified Sample (`n = 60`):** `21` `service_road` segments across `4` Seattle trajectories produce wide `95%` confidence intervals (`LOZO` Macro F1 ~`±0.16`).
2. **Single-City Geographic Scope:** Evaluated exclusively in Seattle, WA (`I-5`, `I-90`, `SR-522`, Bellevue/Green Lake corridors). External-city transfer is untested.
3. **Class-Definition Boundary Errors:** Concentrated errors occur at high-speed parallel/express zones (`UTM10N_1500M_E367_N3520` Green Lake, `UTM10N_1500M_E366_N3515` I-5 ramps) and slow curved `motorway_link` ramps mimicking local speeds.
4. **Exhausted `highway=service` Pool:** All `41` `highway=service` segments touched by the 4 Seattle trajectories were already reviewed in v1; further scaling requires new driving trajectories covering true frontage/service corridors.
5. **OSM Dependency (Set G Only):** Secondary Set G relies on neighbor OSM `highway` tags, introducing circularity if upstream map-matching selects an incorrect parallel way. Primary Set F avoids all OSM `highway`-tag dependency.
6. **Binary Scope & Mitigation:** Binary models cannot natively classify ordinary urban arterials; inference therefore applies optional `URBAN_ARTERIAL_OR_COLLECTOR` gating plus strict missingness/invalid-input abstention (`>20%` missing required features or missing core speed → `UNCERTAIN`).
