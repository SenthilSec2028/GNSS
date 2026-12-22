# Seattle Additional Human-Review Queue Report (v1)

**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Generated:** 2026-12-20 13:13:46 UTC  
**Additional Queue CSV:** `data/labels/seattle/seattle_additional_human_review_queue_v1.csv` (`200` unique unreviewed OSM road IDs; IDs `HRQ_0121`–`HRQ_0320`)  
**Intended Separate Decisions Output:** `data/labels/seattle/seattle_additional_human_review_decisions_v1.csv`  
**Existing Baseline Preserved:** `seattle_human_review_decisions_v1.csv` (`120` reviewed → `60` verified: `39` `highway`, `21` `service_road`, `48` `ambiguous`, `12` `excluded`)  

> [!CAUTION]
> **Zero Fabricated Labels (`0` of `200` reviewed):** Every row in `seattle_additional_human_review_queue_v1.csv` has a blank `human_review_label`, blank `verification_source`, blank `reviewer_notes`, and `review_status = needs_review`. Selection used strictly OSM structural tags, spatial geometry, trajectory/corridor diversity, and `ref/prec` disagreement flags — **zero ML model predictions were used**.

---

## 1. Existing Data Audit & Key Dataset Gaps

- **Full Precision Trajectory Coverage:** `306,214` synchronized `10 Hz` epochs (`30,625` `1 Hz` anchors) joined `1:1` between `amazon_gnss_trajectory_labels_v2.csv` and `amazon_gnss_features_v2.csv` (`0` null `prec_matched_osm_id`; `0` road IDs unique to non-anchor `10 Hz` rows).
- **Total Unique OSM Roads Touched (`precision`):** **`918`** (`120` already reviewed in v1; **`798`** unreviewed eligible roads across **`44`** `1.5 km` UTM Zone 10N corridors, including **`14` brand-new zones** never reviewed in v1).
- **Critical Fleet Reality (`0` Remaining `highway=service` Roads):** All **`41/41`** `highway=service` OSM IDs touched by the 4 Seattle trajectories (`26` `service_road`-prior + `15` off-street `driveway`/`parking_aisle`), the sole `primary_link` ID, and all `25` `ref_matched_osm_id` `service_road`-prior IDs were **already reviewed in v1**. Therefore, additional `service_road` candidates from these 4 trajectories must be sourced from non-`highway=service` environments where v1 human review actually found `service_road` labels (`15` of the `21` verified `service_road`s came from `primary`, `tertiary`, `secondary`, `residential`, `primary_link`, `motorway_link`, and `motorway`!).
- **Existing ML60 Corridor Imbalance:** Of `21` corridor zones in `human_verified_ml_features.csv`, only **`10`** contain any `service_road` label, while **`11`** contain exclusively `highway` (notably Eastside I-90 zones `E368–E374_N3513`). `trajectory_03` holds only `3` verified `service_road`s vs. `9` `highway`s.

---

## 2. Additional Review Queue Composition (`n = 200`)

### By Candidate Category (Zero-ML Selection Rules)

| `candidate_category` | Count | Selection Rule & Gap Addressed |
|---|---:|---|
| `highway_ramp_link` | 34 | **100%** of all unreviewed `motorway_link` ramps (`3/25` ramps in v1 were verified `service_road`) |
| `highway_mainline` | 30 | Stratified `motorway` subset (of `49` available; prioritizes bridges/tunnels & corridor/trajectory spread) |
| `local_residential_access` | 12 | **100%** of all unreviewed `residential` local-access segments (`1/5` in v1 was verified `service_road`) |
| `tertiary_collector_access` | 42 | **100%** of all unreviewed `tertiary` segments (`2/5` = `40%` in v1 were verified `service_road`) |
| `frontage_parallel_candidate` | 48 | Diverse `primary`/`secondary` ways within `<= 75 m` of `motorway`/`motorway_link` (of `62` available) |
| `new_corridor_arterial_candidate` | 34 | `primary`/`secondary` prioritizing all `14` brand-new corridor zones, unreviewed `auto_review`, and disagreements |
| *`highway=service` (general/alley/off-street)* | *0* | *None remain unreviewed (`41/41` already reviewed in v1)* |

### By OSM Highway Tag, Prior Class & Browser Review Priority Tier

| Breakdown Dimension | Counts |
|---|---|
| `osm_highway` | `primary`=48, `tertiary`=42, `secondary`=34, `motorway_link`=34, `motorway`=30, `residential`=12 |
| `osm_prior_road_class` *(NOT ground truth)* | `ambiguous`=136, `highway`=64 |
| `review_priority_tier` *(exact v1 semantics)* | `P4_highway_mainline_or_surface_baseline`=163, `P3_ramp_connector_or_disagreement`=37 |
| Special audit coverage | `ref/prec` disagreements: **`5/5`**; unreviewed `auto_review` rows: **`3/3`**; bridges/tunnels: **`28`** |

### Geographic & Trajectory Distribution

- **Distinct `1.5 km` Corridor Zones Covered:** **`44`** of `44` unreviewed zones (**`14/14` brand-new zones** never reviewed in v1!).

| `trajectory_id` | `frontage_parallel_candidate` | `highway_mainline` | `highway_ramp_link` | `local_residential_access` | `new_corridor_arterial_candidate` | `tertiary_collector_access` | **Total** |
|---|---:|---:|---:|---:|---:|---:|---:|
| trajectory_01 | 17 | 14 | 11 | 0 | 5 | 4 | **51** |
| trajectory_02 | 15 | 5 | 10 | 9 | 2 | 9 | **50** |
| trajectory_03 | 7 | 2 | 6 | 2 | 20 | 12 | **49** |
| trajectory_04 | 9 | 9 | 7 | 1 | 7 | 17 | **50** |
| **All** | 48 | 30 | 34 | 12 | 34 | 42 | **200** |

### Brand-New Corridor Zones Added (`14` Zones, `25` Candidates)

| `corridor_zone_id` | Candidates | `osm_highway` Mix |
|---|---:|---|
| `UTM10N_1500M_E366_N3514` | 7 | `tertiary`=5, `secondary`=2 |
| `UTM10N_1500M_E367_N3515` | 1 | `secondary`=1 |
| `UTM10N_1500M_E367_N3521` | 2 | `primary`=2 |
| `UTM10N_1500M_E368_N3523` | 2 | `primary`=2 |
| `UTM10N_1500M_E368_N3525` | 1 | `primary`=1 |
| `UTM10N_1500M_E369_N3520` | 1 | `secondary`=1 |
| `UTM10N_1500M_E369_N3525` | 1 | `primary`=1 |
| `UTM10N_1500M_E370_N3520` | 1 | `secondary`=1 |
| `UTM10N_1500M_E370_N3521` | 1 | `primary`=1 |
| `UTM10N_1500M_E370_N3526` | 2 | `primary`=2 |
| `UTM10N_1500M_E371_N3523` | 2 | `secondary`=2 |
| `UTM10N_1500M_E373_N3518` | 2 | `primary`=2 |
| `UTM10N_1500M_E373_N3519` | 1 | `primary`=1 |
| `UTM10N_1500M_E373_N3520` | 1 | `primary`=1 |

---

## 3. Eligibility, Exclusion & Duplicate Checks

| Check | Result |
|---|---:|
| Unique `queue_id` (`HRQ_0121`–`HRQ_0320`) | **`200 / 200` (`PASS`)** |
| Overlap with v1 `queue_id` (`HRQ_0001`–`HRQ_0120`) | **`0` (`PASS`)** |
| Unique `matched_osm_id` within additional queue | **`200 / 200` (`PASS`)** |
| Overlap with v1 `120` reviewed `matched_osm_id`s | **`0` (`PASS`)** |
| Exact `1:1` timestamp join to `amazon_gnss_features_v2.csv` | **`200 / 200` (`PASS`)** |
| Blank `human_review_label`, `verification_source`, `reviewer_notes` | **`200 / 200` (`PASS`)** |
| Protected existing artifacts verified byte-identical (SHA-256) | **`14 / 14` (`PASS`)** |

### Why Remaining Unreviewed Roads Were Excluded from This `200`-Road Queue
- **`120` previously reviewed roads:** Excluded strictly to prevent duplicate labeling across v1 and v2.
- **`598` eligible unreviewed roads deferred** (`motorway`=19, `primary`=331, `secondary`=248): Deferred purely by quota caps (`30/49` motorways to avoid worsening highway skew, and `82/661` primary/secondary arterials prioritizing parallel-to-highway `<= 75 m` roads and all `14` brand-new corridor zones first).
- **Important Note on True Frontage/Service Coverage:** Because these 4 Seattle trajectories exhaust all `41` `highway=service` ways, if human review still leaves `service_road` underrepresented after these 200 candidates, additional driving trajectories over dedicated frontage/service roads will be required.

---

## 4. Expected Contribution to Dataset Balance *(Illustrative v1 Rates — NOT Ground Truth)*

Using v1's empirical human-review conversion rates strictly as an order-of-magnitude planning estimate (actual labels depend entirely on human inspection):

| `osm_highway` | Queue Count | v1 `highway` Rate | v1 `service_road` Rate | v1 `ambiguous`/`excluded` Rate |
|---|---:|---:|---:|---:|
| `motorway` | 30 | 76.0% | 8.0% | 16.0% |
| `motorway_link` | 34 | 76.0% | 12.0% | 12.0% |
| `primary` | 48 | 12.5% | 37.5% | 50.0% |
| `secondary` | 34 | 0.0% | 10.0% | 90.0% |
| `tertiary` | 42 | 0.0% | 40.0% | 60.0% |
| `residential` | 12 | 0.0% | 20.0% | 80.0% |

- **Illustrative Rough Addition (NOT verified labels):** ~`55` additional `highway`, ~`47` additional `service_road`, and ~`98` `ambiguous`/`excluded` — potentially growing the binary dataset from `60` (`39` HW / `21` SR) toward ~`162` segments (~`94` HW / ~`68` SR) across up to **`46`** distinct `1.5 km` corridor zones.

---

## 5. Browser Review Tool Compatibility & Launch Command

The CSV preserves **all `54` v1 columns in exact original order** followed by `candidate_category`, `selection_reason`, `is_new_corridor_zone`, `dist_to_nearest_motorway_m`, `gnss_feature_join_key`, and `8` GNSS summary feature references (`sog_roll10s_mean_mps`, `sog_roll10s_std_mps`, `cog_circ_std_10s_deg`, `stop_frac_10s`, `prec_evpe_m`, `prec_pos_mode`, `path_dist_5s_m`, `tortuosity_10s`). Coordinates, OSM tags, and reference GNSS fields are strictly for human map inspection — **never future ML model inputs**.

```powershell
uv run python app/manual_review_app.py --source-csv data/labels/seattle/seattle_additional_human_review_queue_v1.csv --output-csv data/labels/seattle/seattle_additional_human_review_decisions_v1.csv --port 8502
```

*(Note: `app/manual_review_app.py` was left unmodified to preserve existing tools. Its tier dropdown displays cosmetic v1 counts like `(26)` / `(120)` and auto-falls back cleanly to `All Tiers` because this additional queue has `0` unreviewed `P1_service_road_candidate` rows; filtering, map overlays, URLs, and save/resume all work identically on the new CSV.)*
