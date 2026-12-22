# Seattle Human-Review Road-Labeling Queue Validation Report (v1)

**Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Generated:** 2026-12-07 16:29:58 UTC  
**Review Queue CSV:** `data/labels/seattle/seattle_human_review_queue_v1.csv` (`120` candidate rows)  
**Trajectory & Feature Sources:** `data/labels/seattle/amazon_gnss_trajectory_labels_v2.csv` + `amazon_gnss_features_v2.csv` (`stream=precision`, `is_1hz_anchor=True`)  
**OSM Road Network Source:** `data/labels/seattle/seattle_roads_labeled_v2.geojson` (`41,552` features)  

> [!CAUTION]
> **Human Labels Are Unverified (`0` of `120` reviewed):** Every row in `seattle_human_review_queue_v1.csv` has a blank `human_review_label` and `review_status = needs_review`. All `osm_prior_road_class` and `prior_auto_review_label` values are preserved strictly for comparison/triage and are **NOT** verified ground truth.

---

## 1. Queue Summary & Diversity Audit

| Metric | Count | Notes |
|---|---:|---|
| **Total candidate roads in queue** | **120** | Strictly `1` precision `1 Hz` epoch per unique `matched_osm_id` |
| **Unique OSM road IDs (`matched_osm_id`)** | **120** | Duplicate `matched_osm_id` rows: `0` (`PASS`) |
| **Unique corridor zones (`1.5 km` UTM Zone 10N)** | **32** | Prevents single-linkage chaining across Seattle highways |
| **Human-verified rows (`human_review_label` filled)** | **0** | Unreviewed (`blank` + `needs_review`): **120** |
| Candidates with prior unverified `auto_review_label` | 81 | Preserved strictly in `prior_auto_review_label` |
| New candidates without prior auto-review | 39 | Expands coverage beyond the 200-row sample |

### Candidate Composition by OSM Prior & Role (`NOT` Human Ground Truth)

| Bucket | Count | Distinct `matched_osm_id` | Distinct `1.5 km` Corridor Zones | Availability Note |
|---|---:|---:|---:|---|
| `osm_prior_road_class = highway` | 50 | 50 | 15 | `motorway` mainline + `motorway_link` ramps (of `133` total in precision trajectories) |
| `osm_prior_road_class = service_road` | 26 | 26 | **7** | **100% of all `service_road`-prior OSM IDs** in precision trajectories (`unspecified` + `alley`) |
| Off-street `highway=service` (`ambiguous` prior) | 15 | 15 | 3 | **100% of precision `driveway`/`parking_aisle`** segments kept separate for audit |
| Surface / connector `ambiguous` (excl. `service`) | 29 | 29 | 19 | Includes `primary_link`, prior `auto=service_road` conflicts (`770771941`, `1259143188`), and disagreements |
| *Candidate excluded (`human_review_label=excluded`)* | *0* | *0* | *0* | Populated only during human verification |

### Breakdown by Structural Role (`road_role_category`)

| `road_role_category` | Candidate Roads |
|---|---:|
| `motorway_link_ramp` | 25 |
| `motorway_mainline` | 25 |
| `service_general_or_frontage` | 19 |
| `surface_secondary` | 10 |
| `service_offstreet_parking_aisle` | 8 |
| `surface_primary` | 8 |
| `service_through_alley` | 7 |
| `service_offstreet_driveway` | 7 |
| `surface_tertiary` | 5 |
| `surface_residential` | 5 |
| `surface_connector_primary_link` | 1 |

### Trajectory Distribution (Representative Precision `1 Hz` Anchor per Road)

| `trajectory_id` | `highway` (prior) | `service_road` (prior) | `ambiguous` (prior) | Total Candidates |
|---|---:|---:|---:|---:|
| **trajectory_01** | 14 | 2 | 11 | 27 |
| **trajectory_02** | 12 | 15 | 18 | 45 |
| **trajectory_03** | 12 | 2 | 7 | 21 |
| **trajectory_04** | 12 | 7 | 8 | 27 |

### `service_road`-Prior Corridor Distribution (`26` Unique Roads Across `7` Corridor Zones)

| `corridor_zone_id` | Road Count | OSM Road IDs | Role Subtypes |
|---|---:|---|---|
| `UTM10N_1500M_E366_N3515` | 2 | `1070101854, 1070101856` | `service_through_alley` |
| `UTM10N_1500M_E366_N3516` | 6 | `264976218, 335668922, 176238025, 174329805, 330872729, 25788828` | `service_general_or_frontage, service_through_alley` |
| `UTM10N_1500M_E367_N3520` | 10 | `958306708, 958306711, 958306660, 958306707, 366224115, 958306713, 366224109, 958306658, 958306669, 958306670` | `service_general_or_frontage` |
| `UTM10N_1500M_E370_N3524` | 1 | `969690101` | `service_general_or_frontage` |
| `UTM10N_1500M_E370_N3525` | 1 | `358217843` | `service_general_or_frontage` |
| `UTM10N_1500M_E373_N3515` | 5 | `762971756, 593998050, 454934768, 762971755, 436279140` | `service_general_or_frontage` |
| `UTM10N_1500M_E373_N3516` | 1 | `108384166` | `service_general_or_frontage` |

### Missing Metadata Counts Across Queue (`120` Rows)

| Metadata Field | Blank / Missing Count | Notes |
|---|---:|---|
| `osm_name` | 80 | Genuine OSM absence (not fabricated) |
| `osm_ref` | 88 | Genuine OSM absence (not fabricated) |
| `osm_service_subtype` | 98 | Genuine OSM absence (not fabricated) |
| `osm_maxspeed` | 49 | Genuine OSM absence (not fabricated) |
| `osm_lanes` | 33 | Genuine OSM absence (not fabricated) |
| `road_geometry_wkt` | 0 | Genuine OSM absence (not fabricated) |
| `nearby_roads_within_75m` | 0 | Genuine OSM absence (not fabricated) |
| `prior_auto_review_id` | 39 | Genuine OSM absence (not fabricated) |

---

## 2. Human-Review Instructions & Allowed Labels

Enter decisions strictly in `human_review_label` (keep `auto_review_label` and `osm_prior_road_class` untouched):

| `human_review_label` | Meaning |
|---|---|
| `highway` | Main highway carriageway (controlled-access freeway mainline or dedicated freeway interchange ramp) |
| `service_road` | Road providing local access or service alongside a main road (through-capable frontage road or public access alley) |
| `ambiguous` | Cannot confidently determine road category (surface arterial/street, driveway, parking aisle, tunnel lid, tree occlusion, or unresolved GNSS scatter) |
| `excluded` | Invalid, irrelevant, or unsuitable candidate (e.g., severe GNSS mismatch onto wrong facility such as high-speed `~25 m/s` freeway vehicle snapped to Park & Ride service road) |

### Workflow Steps
1. Open a working copy of `data/labels/seattle/seattle_human_review_queue_v1.csv` (or load it into QGIS as `EPSG:4326` points using `prec_lon_deg` as `X` and `prec_lat_deg` as `Y`, alongside `data/labels/seattle/seattle_roads_labeled_v2.geojson` for geometry context).
2. Inspect priority **`P1_service_road_candidate`** and **`P2_offstreet_service_or_auto_service_check`** rows first using independent aerial/orthophoto imagery, street-level imagery where available, `osm_way_url`, `osm_map_url`, `prec_sog_mps`, `prec_cog_deg`, and `nearby_roads_within_75m`.
3. Pay special attention to Green Lake / I-5 rows (`958306658`, `958306660`, `958306669`, `958306670`) where `prec_sog_mps` is `~24–25 m/s` next to I-5—verify whether the GNSS epoch occurred on I-5 vs. the service bay (mark `excluded` or `ambiguous` if mismatched).
4. Record your label in `human_review_label`, document the source in `verification_source`, add concise justification in `reviewer_notes`, and update `review_status` to `reviewed`.

---

## 3. Data Gap & Future Leakage-Resistant Evaluation Readiness

- **Objective Fleet Limitation (Not Fabricated):** Across all `306,214` precision epochs of the 4 existing Seattle trajectories, map-matching touched only **`26`** `service_road`-prior OSM IDs across **`7`** `1.5 km` UTM zones and **`15`** off-street `highway=service` (`driveway`/`parking_aisle`) IDs across **`3`** zones. If human verification rejects GPS-drifted/alley candidates (e.g., high-speed I-5 mismatches or parking-aisle driveways), new multi-corridor driving data on true frontage roads will still be needed to scale minority coverage further.
- **Leakage-Resistant Split Key:** Preserve `matched_osm_id` and `corridor_zone_id` exclusively for grouped splitting (`train` and `test` must share zero `matched_osm_id`s and ideally zero `corridor_zone_id`s), never as classifier inputs. Exclude coordinates, reference categories, HMM predictions, and `prior_auto_review_label` from `X`.
