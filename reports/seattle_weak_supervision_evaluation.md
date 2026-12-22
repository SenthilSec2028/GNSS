# Seattle Weak-Supervision Evaluation & Candidate Predictions Report (v1)

**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Generated:** 2026-12-20 13:23:19 UTC  
**Predictions CSV (`200` unreviewed candidates):** `data/labels/seattle/seattle_weak_supervision_predictions_v1.csv` (`label_provenance = weak_supervision_unverified`)  
**Validation Set (Eval-Only, Unmodified):** `60` human-verified v1 samples (`39` `highway`, `21` `service_road`) from `seattle_human_review_decisions_v1.csv` ∩ `human_verified_ml_features.csv`  

> [!CAUTION]
> **Weak Labels Are NOT Verified Ground Truth:** All `200` predictions in `seattle_weak_supervision_predictions_v1.csv` are automated weak-supervision outputs — **not** human-verified labels. Validation scores on the `60` v1 samples reflect retrospective agreement on a small sample containing `highway=service` roads (`8/21` verified `service_road`s), whereas the `200` new candidates contain `0` `highway=service` ways. Do **not** report these scores as independently verified accuracy on the new candidates.

---

## 1. Snorkel vs. Transparent Custom Aggregator Assessment (Task 3)

- **Snorkel Availability:** `snorkel` installed = **`False`** (`torch` absent in `.venv`).
- **Selected Approach:** **Transparent Deterministic Weighted-Vote Aggregator** (`quorum >= 2` voting LFs, `agreement >= 0.65` conflict gate; `5` OSM/topology/proximity LFs total weight `5.9` vs. `5` precision-GNSS/continuity LFs total weight `5.3`).
- **Why Better Than Snorkel Here:**
  1. Snorkel's generative `LabelModel` estimates latent LF accuracies/priors via matrix completion / EM assuming large unlabeled volume (typically thousands of rows) and conditional independence across LFs. On `n = 200` candidates with correlated OSM/speed heuristic LFs, generative EM estimates are unstable and risk silent label inversion.
  2. Our custom aggregator requires zero parameter fitting on `v60` (avoiding overfitting to `60` samples), provides exact auditable vote/weight/evidence provenance per row, explicitly flags `cross_modal_conflict` (OSM vs. GNSS disagreement), and cleanly emits `ABSTAIN` instead of forcing ambiguous roads into binary classes.
  3. **Weighted vs. Unweighted Agreement on `200` Candidates:** Weighted and unweighted majority aggregators agree on **`97.0%`** of candidates (`194/200`).

---

## 2. Validation Against the `60` Human-Verified Samples (Evaluation Only)

| Aggregator | Coverage (`n/60`) | Abstention Rate | Selective Accuracy | Macro P / R | **Selective Macro F1** | `HW` P / R / F1 | `SR` P / R / F1 |
|---|---:|---:|---:|---|---:|---|---|
| **Weighted Conflict-Aware** *(Primary)* | **86.7%** (52/60) | **13.3%** (8/60) | **0.942** | 0.933 / 0.910 | **0.921** | 0.950 / 0.974 / 0.962 | 0.917 / 0.846 / 0.880 |
| Unweighted Majority *(Comparison)* | 86.7% (52/60) | 13.3% (8/60) | 0.942 | 0.933 / 0.910 | 0.921 | 0.950 / 0.974 / 0.962 | 0.917 / 0.846 / 0.880 |

### Confusion Matrices on `v60` (Weighted Primary Aggregator)

**Selective `2×2` (Covered Only, `n = 52`):**
| True \ Predicted | `SERVICE_ROAD` | `HIGHWAY` |
|---|---:|---:|
| **`SERVICE_ROAD`** | **11** | 2 |
| **`HIGHWAY`** | 1 | **38** |

**Full `2×3` Including Abstentions (`n = 60`):**
| True \ Predicted | `SERVICE_ROAD` | `HIGHWAY` | `ABSTAIN` |
|---|---:|---:|---:|
| **`SERVICE_ROAD`** (`21`) | **11** | 2 | 8 |
| **`HIGHWAY`** (`39`) | 1 | **38** | 0 |

### Separate Abstention Check on Non-Binary v1 Rows (`48` `ambiguous` + `12` `excluded`)

| v1 Human Label | `HIGHWAY` | `SERVICE_ROAD` | `ABSTAIN` | Abstention % |
|---|---:|---:|---:|---:|
| `ambiguous` (`48`) | 2 | 40 | 6 | 12.5% |
| `excluded` (`12`) | 2 | 9 | 1 | 8.3% |

*(Note: Because `ambiguous` includes urban arterials/parking aisles and `excluded` includes high-speed GPS mismatches on `highway=service`, weak LFs naturally fire on some `excluded`/`ambiguous` cases — underscoring why weak-label predictions still need targeted spot-checking.)*

### Per-Labeling-Function Diagnostics (`v60` Eval-Only & `q200` Coverage)

| LF Name | Family | Weight | `v60` Coverage (`n/60`) | `v60` HW Prec (`n_hw`) | `v60` SR Prec (`n_sr`) | `q200` Coverage (`n/200`) | `q200` HW / SR / ABSTAIN |
|---|---|---:|---:|---|---|---:|---|
| `lf_osm_highway_tag` | `osm_attr` | 1.5 | 86.7% (52/60) | 0.884 (`43`) | 1.000 (`9`) | 38.0% (76/200) | 64 / 12 / 124 |
| `lf_osm_maxspeed_ref` | `osm_attr` | 1.2 | 43.3% (26/60) | 0.909 (`22`) | 1.000 (`4`) | 55.0% (110/200) | 35 / 75 / 90 |
| `lf_osm_access_geometry` | `osm_attr` | 1.0 | 58.3% (35/60) | 0.929 (`28`) | 1.000 (`7`) | 58.0% (116/200) | 64 / 52 / 84 |
| `lf_road_connectivity` | `topology` | 1.2 | 85.0% (51/60) | 0.923 (`39`) | 1.000 (`12`) | 76.0% (152/200) | 59 / 93 / 48 |
| `lf_nearby_motorway_rel` | `proximity` | 1.0 | 28.3% (17/60) | 0.933 (`15`) | 1.000 (`2`) | 10.5% (21/200) | 14 / 7 / 179 |
| `lf_gnss_speed_level` | `gnss_speed` | 1.5 | 73.3% (44/60) | 0.848 (`33`) | 0.909 (`11`) | 72.0% (144/200) | 51 / 93 / 56 |
| `lf_gnss_speed_stability` | `gnss_speed` | 1.0 | 73.3% (44/60) | 0.838 (`37`) | 0.857 (`7`) | 59.0% (118/200) | 61 / 57 / 82 |
| `lf_gnss_heading_consistency` | `gnss_heading` | 1.0 | 43.3% (26/60) | 0.842 (`19`) | 0.857 (`7`) | 35.0% (70/200) | 31 / 39 / 130 |
| `lf_gnss_accel_movement` | `gnss_accel` | 1.0 | 55.0% (33/60) | 0.833 (`24`) | 0.667 (`9`) | 47.5% (95/200) | 35 / 60 / 105 |
| `lf_trajectory_continuity` | `continuity` | 0.8 | 33.3% (20/60) | 0.875 (`8`) | 0.417 (`12`) | 29.0% (58/200) | 23 / 35 / 142 |

### Disagreements on Covered `v60` Samples (`3` Rows)

| `queue_id` | `osm_highway` | Speed (`m/s`) | True Human | Weak Pred | Agree / Conf | Evidence |
|---|---|---:|---|---|---:|---|
| `HRQ_0060` | `motorway_link` | 9.95 | `HIGHWAY` | `SERVICE_ROAD` | 0.75 / 0.75 | `HW[osm_highway_tag(hw=motorway_link)] | SR[gnss_speed_level(sog10=8.5m/s); gnss_speed_stability(unstable_low(sd=2.11,stop=0.00)); gnss_heading_consistency(turning(r1=15.01,c10=17.5)); gnss_accel_movement(high_dyn(a1=0.11,j1=0.30,t10=1.036))]` |
| `HRQ_0073` | `motorway` | 23.92 | `SERVICE_ROAD` | `HIGHWAY` | 0.91 / 0.91 | `HW[osm_highway_tag(hw=motorway); osm_maxspeed_ref(maxspeed=60mph); osm_access_geometry(oneway,lanes=5.0,len=7m); road_connectivity(pure_hw_conn(3)); gnss_speed_level(sog10=24.1m/s); gnss_speed_stability(steady_cruise(s30=25.2,sd=0.41)); gnss_accel_movement(low_dyn(a1=0.09,t10=1.001))] | SR[trajectory_continuity(short_local(n1hz=1,len=7m))]` |
| `HRQ_0111` | `motorway` | 24.87 | `SERVICE_ROAD` | `HIGHWAY` | 1.00 / 1.00 | `HW[osm_highway_tag(hw=motorway); osm_maxspeed_ref(maxspeed=60mph); osm_access_geometry(oneway,lanes=4.0,len=573m); road_connectivity(pure_hw_conn(2)); nearby_motorway_rel(isolated_mw_corridor(n30=2)); gnss_speed_level(sog10=25.0m/s); gnss_speed_stability(steady_cruise(s30=25.8,sd=0.22)); gnss_heading_consistency(smooth_hdg(r1=0.65,c10=1.5)); gnss_accel_movement(low_dyn(a1=-0.04,t10=1.000))]` |

---

## 3. Weak-Supervision Predictions on the `200` Additional Candidates

- **`HIGHWAY`:** **`64`** (`32.0%`)
- **`SERVICE_ROAD`:** **`117`** (`58.5%`)
- **`ABSTAIN`:** **`19`** (`9.5%` — kept unforced for human decision!)
- **Cross-Modal OSM-vs-GNSS Conflicts Flagged:** **`21`** candidates (prime spot-check priority).
- **Unweighted Comparison (`q200`):** `HIGHWAY`=66, `SERVICE_ROAD`=119, `ABSTAIN`=15.

### Distribution by `candidate_category`

| `candidate_category` | `ABSTAIN` | `HIGHWAY` | `SERVICE_ROAD` | Total |
|---|---:|---:|---:|---:|
| `frontage_parallel_candidate` | 9 | 2 | 37 | **48** |
| `highway_mainline` | 0 | 30 | 0 | **30** |
| `highway_ramp_link` | 4 | 28 | 2 | **34** |
| `local_residential_access` | 0 | 0 | 12 | **12** |
| `new_corridor_arterial_candidate` | 6 | 4 | 24 | **34** |
| `tertiary_collector_access` | 0 | 0 | 42 | **42** |
| **All** | 19 | 64 | 117 | **200** |

### Distribution by `osm_highway`

| `osm_highway` | `ABSTAIN` | `HIGHWAY` | `SERVICE_ROAD` | Total |
|---|---:|---:|---:|---:|
| `motorway` | 0 | 30 | 0 | **30** |
| `motorway_link` | 4 | 28 | 2 | **34** |
| `primary` | 10 | 6 | 32 | **48** |
| `residential` | 0 | 0 | 12 | **12** |
| `secondary` | 5 | 0 | 29 | **34** |
| `tertiary` | 0 | 0 | 42 | **42** |
| **All** | 19 | 64 | 117 | **200** |

### Abstention Reasons (`n = 19` Abstained Candidates)

- `insufficient_quorum(1<2)`: **7** candidates
- `conflicting_evidence(agreement=0.64<0.65)`: **2** candidates
- `conflicting_evidence(agreement=0.53<0.65)`: **2** candidates
- `no_active_lfs`: **2** candidates
- `conflicting_evidence(agreement=0.60<0.65)`: **2** candidates
- `conflicting_evidence(agreement=0.54<0.65)`: **1** candidates
- `conflicting_evidence(agreement=0.56<0.65)`: **1** candidates
- `conflicting_evidence(agreement=0.57<0.65)`: **1** candidates
- `conflicting_evidence(agreement=0.62<0.65)`: **1** candidates

---

## 4. Integrity & Preserved Artifacts Verification

- **Zero reference-GNSS (`ref_*`) fields used** in any LF or aggregator.
- **Zero ML model predictions or `auto_review_label` fields used** in any LF or aggregator.
- **Zero classifiers trained** in this step.
- **Original human labels & existing artifacts verified byte-identical (SHA-256):** **`12 / 12`** (`PASS`).

### Recommended Next Step (Optional Human Spot-Check Before Any Training)
Prioritize manual review of (1) **`cross_modal_conflict = True`** rows, (2) **`SERVICE_ROAD` weak predictions on `primary`/`secondary`/`tertiary`** roads (to verify true frontage/local-access function vs. urban arterial), and (3) **`ABSTAIN`** rows before deciding whether to treat any subset as weak training candidates.
