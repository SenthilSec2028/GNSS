# Seattle GNSS Manual-Review Sample Report (v2 Priors)

**Generated:** 2026-12-03 17:32:48 UTC  
**Source Table (Unmodified):** `data/labels/seattle/amazon_gnss_trajectory_labels_v2.csv` (`306,214` epochs)  
**Output Review CSV:** `data/labels/seattle/amazon_gnss_manual_review_sample_v2.csv` (`200` review rows)  

> **Important Notice:** All `prior_road_class` and `prior_label_rule` values in this sample are **OSM-derived map-matched priors**, **NOT** verified ground-truth labels. Both `human_review_label` and `reviewer_notes` are intentionally left **100% blank** for independent human verification.

---

## 1. Sampling Method & Anti-Clustering Guarantees

1. **Stratified Coverage (`5` strata):** Balances nominal `highway`, nominal `service_road`, nominal `ambiguous`, low-confidence/large-snap cases (`conf_score < 0.5` or `snap_distance_m > 25 m`), and `reference`/`precision` class disagreements.
2. **Temporal De-duplication:** Enforced a minimum `10.0 s` (`>= 100` rows at 10 Hz) gap between distinct sampled epochs within each trajectory (measured minimum gap within any `(trajectory_id, stream)`: **`10.0 s`**).
3. **Spatial & OSM Road Diversity:** Prioritized unseen `~500 m` spatial grid cells and unseen `matched_osm_id`s in round-robin across all 4 trajectories and sub-categories.
4. **Distinct Geographic & Road Spread:** Covers **`147`** distinct matched OSM road IDs across **`140`** distinct ~100 m coordinate neighborhoods.

---

## 2. Sample Composition Counts

### By Sampling Stratum

| `sample_stratum` | Rows | Share (%) |
|---|---:|---:|
| `highway_nominal` | 48 | 24.0% |
| `ambiguous_nominal` | 48 | 24.0% |
| `low_conf_or_high_snap` | 48 | 24.0% |
| `service_road_nominal` | 36 | 18.0% |
| `ref_prec_disagreement` | 20 | 10.0% |

### By GNSS Stream & Trajectory

| Dimension | Category | Rows |
|---|---|---:|
| `stream` | `reference` | 106 |
| `stream` | `precision` | 94 |
| `trajectory_id` | `trajectory_01` | 45 |
| `trajectory_id` | `trajectory_02` | 58 |
| `trajectory_id` | `trajectory_03` | 46 |
| `trajectory_id` | `trajectory_04` | 51 |

### By v2 OSM-Derived Prior Class (`prior_road_class`) & Rule

| `prior_road_class` | Rows |
|---|---:|
| **ambiguous** | 76 |
| **highway** | 72 |
| **service_road** | 52 |

| `prior_label_rule` | Rows |
|---|---:|
| `osm_service_general:unspecified` | 42 |
| `osm_highway:motorway` | 39 |
| `osm_highway:motorway_link` | 33 |
| `osm_surface:secondary` | 28 |
| `osm_surface:primary` | 18 |
| `osm_service_through:alley` | 10 |
| `osm_surface:tertiary` | 10 |
| `osm_surface:residential` | 9 |
| `osm_service_offstreet:driveway` | 7 |
| `osm_service_offstreet:parking_aisle` | 4 |

### Quality & Edge-Case Flag Coverage in Sample

- `flag_ref_prec_class_disagreement == True`: **21** rows
- `flag_snap_gt_25m == True`: **4** rows
- `flag_conf_lt_0_5 == True`: **58** rows
- `flag_ambig_lt_2m == True`: **74** rows
- `flag_motorway_link == True`: **33** rows
- Blank `human_review_label` rows: **200 / 200**
- Blank `reviewer_notes` rows: **200 / 200**
