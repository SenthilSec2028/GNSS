# Amazon GNSS Trajectory-Label Reference Table Report (v2 Priors)

**Generated:** 2026-12-03 17:28:53 UTC  
**Trajectory Input (Unmodified):** `data/processed/amazon_gnss/amazon_gnss_map_matched.csv` (`306,214` rows × `43` cols)  
**Road Label Input (Unmodified):** `data/labels/seattle/seattle_roads_labeled_v2.geojson` (`41,552` features)  
**Output Reference Table:** `data/labels/seattle/amazon_gnss_trajectory_labels_v2.csv` (`306,214` rows × `59` cols)  

> **Important Methodological Notice:** All joined `ref_v2_road_class` and `prec_v2_road_class` values are **OSM-derived road-category priors** propagated via HMM map matching, **NOT** verified trajectory ground truth. All `306,214` rows (including `ambiguous` and low-quality matches) are retained without silent filtering.

---

## 1. Row Count & Join Coverage Verification

| Verification Check | Reference (`ref_matched_osm_id`) | Precision (`prec_matched_osm_id`) |
|---|---:|---:|
| **Input / Output Row Count Match** | `306,214` / `306,214` | `306,214` / `306,214` |
| **Matched to `seattle_roads_labeled_v2.geojson`** | **306,214 (100.0000%)** | **306,214 (100.0000%)** |
| **Unmatched Rows** | `0` | `0` |
| **`matched_highway == v2.highway` (100% check)** | `True` | `True` |
| **Nulls in Joined `v2_road_class`** | `0` | `0` |

---

## 2. Joined v2 OSM-Derived Prior Class Counts

| `road_class` Prior | Reference Epochs (%) | Precision Epochs (%) |
|---|---:|---:|
| **highway** | 34,670 (11.32%) | 34,990 (11.43%) |
| **service_road** | 6,640 (2.17%) | 6,390 (2.09%) |
| **ambiguous** | 264,904 (86.51%) | 264,834 (86.49%) |
| **Total** | **306,214 (100.00%)** | **306,214 (100.00%)** |

### Reference vs. Precision v2 Prior Cross-Tabulation

```
prec_v2_road_class  highway  service_road  ambiguous
ref_v2_road_class                                   
highway               34560             0        110
service_road              0          6260        380
ambiguous               430           130     264344
```

---

## 3. Quality, Disagreement & Context Flag Counts

| Flag Column | True Count | Share (%) | Meaning |
|---|---:|---:|---|
| `flag_ref_prec_class_disagreement` | 1,050 | 0.34% | `ref_v2_road_class != prec_v2_road_class` |
| `flag_ref_snap_gt_25m` | 1,170 | 0.38% | `ref_snap_dist_m > 25.0 m` |
| `flag_prec_snap_gt_25m` | 1,180 | 0.39% | `prec_snap_dist_m > 25.0 m` |
| `flag_ref_conf_lt_0_5` | 57,750 | 18.86% | `ref_conf_score < 0.5` |
| `flag_prec_conf_lt_0_5` | 58,730 | 19.18% | `prec_conf_score < 0.5` |
| `flag_ref_ambig_lt_2m` | 88,101 | 28.77% | `ref_ambiguity_m < 2.0 m` |
| `flag_prec_ambig_lt_2m` | 91,101 | 29.75% | `prec_ambiguity_m < 2.0 m` |
| `flag_ref_motorway_link` | 11,720 | 3.83% | `ref_matched_highway == 'motorway_link'` |
| `flag_prec_motorway_link` | 11,740 | 3.83% | `prec_matched_highway == 'motorway_link'` |

### Per-Trajectory Breakdown (Reference & Precision v2 Priors)

| `trajectory_id` | Epochs | Ref `highway` | Ref `service_road` | Ref `ambiguous` | Prec `highway` | Prec `service_road` | Prec `ambiguous` | Class Disagreements |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **trajectory_01** | 70,341 | 8,210 | 670 | 61,461 | 8,260 | 650 | 61,431 | 70 |
| **trajectory_02** | 85,561 | 8,430 | 2,200 | 74,931 | 8,390 | 2,320 | 74,851 | 320 |
| **trajectory_03** | 70,411 | 9,500 | 1,650 | 59,261 | 9,660 | 1,640 | 59,111 | 170 |
| **trajectory_04** | 79,901 | 8,530 | 2,120 | 69,251 | 8,680 | 1,780 | 69,441 | 490 |

---

## 4. Added Columns & Leakage Caution

- **Preserved Original Columns:** All `43` columns from `amazon_gnss_map_matched.csv` retained unchanged.
- **Added Prior Fields (6):** `ref_v2_road_class`, `ref_v2_label_rule`, `ref_v2_label_reason`, `prec_v2_road_class`, `prec_v2_label_rule`, `prec_v2_label_reason`
- **Added Flag & Provenance Fields (10):** `flag_ref_prec_class_disagreement`, `flag_ref_snap_gt_25m`, `flag_prec_snap_gt_25m`, `flag_ref_conf_lt_0_5`, `flag_prec_conf_lt_0_5`, `flag_ref_ambig_lt_2m`, `flag_prec_ambig_lt_2m`, `flag_ref_motorway_link`, `flag_prec_motorway_link`, `prior_provenance`
- **Downstream ML Caution:** When constructing supervised feature matrices `X`, exclude `*_matched_*`, `*_v2_*`, agreement flags, and `ref_*` columns (when evaluating `prec_*`) to avoid label leakage.
