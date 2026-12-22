# Seattle Road-Label Dataset Mapping Report — Version 2

**Generated:** 2026-12-03 17:20:05 UTC  
**Source GeoJSON (Unmodified):** `data/raw/osm/seattle/seattle_roads.geojson`  
**v1 Labeled GeoJSON (Unmodified):** `data/labels/seattle/seattle_roads_labeled.geojson`  
**v2 Labeled GeoJSON:** `data/labels/seattle/seattle_roads_labeled_v2.geojson`  
**CRS:** `EPSG:4326`  

> **Important Methodological Note:** These 3-class labels are deterministic OSM-tag-derived road categories (`highway`, `service_road`, `ambiguous`). They are **NOT** verified ground-truth trajectory labels, and no GNSS trajectory labels were modified.

---

## 1. v2 3-Class Mapping Summary

Total Road Features: **41,552**  
Total Network Length: **3,895.46 km**  

| `road_class` | Feature Count | Share (%) | Total Length (km) | v2 Mapping Definition |
|---|---:|---:|---:|---|
| **highway** | 1,444 | 3.48% | 282.92 km | `motorway`, `motorway_link` (with no conflicting `service=*` subtype) |
| **service_road** | 9,039 | 21.75% | 684.06 km | `highway=service` with no `service` subtype or `service=alley` |
| **ambiguous** | 31,069 | 74.77% | 2,928.47 km | `trunk`, `trunk_link`, surface arterials/collectors/residential, off-street `service` subtypes, conflicting `highway`+`service` tags, missing/unrecognized |

---

## 2. Breakdown by Rule (`label_rule`)

| `road_class` | `label_rule` | Feature Count | Length (km) |
|---|---|---:|---:|
| `ambiguous` | `osm_service_offstreet:driveway` | 9,367 | 382.19 |
| `ambiguous` | `osm_surface:residential` | 9,236 | 1,503.78 |
| `ambiguous` | `osm_service_offstreet:parking_aisle` | 4,911 | 315.29 |
| `ambiguous` | `osm_surface:secondary` | 2,684 | 240.79 |
| `ambiguous` | `osm_surface:primary` | 2,193 | 157.25 |
| `ambiguous` | `osm_surface:tertiary` | 1,903 | 295.14 |
| `ambiguous` | `osm_service_offstreet:drive-through` | 303 | 8.54 |
| `ambiguous` | `osm_trunk:trunk` | 221 | 14.10 |
| `ambiguous` | `osm_surface:primary_link` | 135 | 6.28 |
| `ambiguous` | `osm_surface:secondary_link` | 54 | 2.07 |
| `ambiguous` | `osm_service_offstreet:emergency_access` | 24 | 1.12 |
| `ambiguous` | `osm_surface:tertiary_link` | 19 | 0.65 |
| `ambiguous` | `conflict:highway_with_service_subtype` | 9 | 0.74 |
| `ambiguous` | `osm_trunk:trunk_link` | 8 | 0.48 |
| `ambiguous` | `osm_service_offstreet:slipway` | 2 | 0.06 |
| `highway` | `osm_highway:motorway_link` | 865 | 129.14 |
| `highway` | `osm_highway:motorway` | 579 | 153.79 |
| `service_road` | `osm_service_general:unspecified` | 7,912 | 502.18 |
| `service_road` | `osm_service_through:alley` | 1,127 | 181.88 |

---

## 3. OSM `highway` Category Cross-Tabulation & Tag Conflicts

```
road_class      highway  service_road  ambiguous
highway                                         
motorway            579             0          0
motorway_link       865             0          0
primary               0             0       2193
primary_link          0             0        135
residential           0             0       9244
secondary             0             0       2684
secondary_link        0             0         54
service               0          9039      14607
tertiary              0             0       1903
tertiary_link         0             0         19
trunk                 0             0        222
trunk_link            0             0          8
```

**Conflicting `highway` + `service=*` features detected (`9`):**

| `osm_id` | `highway` | `name` | `osm_service_subtype` | `road_class` | `label_reason` |
|---|---|---|---|---|---|
| `55334406` | `residential` | 72nd Avenue Northeast | `driveway` | `ambiguous` | Conflicting tags: highway=residential has service=driveway |
| `60714143` | `residential` | Gale Place South | `alley` | `ambiguous` | Conflicting tags: highway=residential has service=alley |
| `144970478` | `residential` | Temple Street | `driveway` | `ambiguous` | Conflicting tags: highway=residential has service=driveway |
| `161368748` | `residential` | Northeast 171st Lane | `parking_aisle` | `ambiguous` | Conflicting tags: highway=residential has service=parking_aisle |
| `221081491` | `residential` | Northeast 71st Street | `driveway` | `ambiguous` | Conflicting tags: highway=residential has service=driveway |
| `229954798` | `residential` | Southeast 29th Street | `driveway` | `ambiguous` | Conflicting tags: highway=residential has service=driveway |
| `245905324` | `residential` | 100th Avenue Southeast | `driveway` | `ambiguous` | Conflicting tags: highway=residential has service=driveway |
| `294081691` | `residential` | 51st Avenue Northeast | `driveway` | `ambiguous` | Conflicting tags: highway=residential has service=driveway |
| `1200990348` | `trunk` | Colman Dock | `driveway` | `ambiguous` | Conflicting tags: highway=trunk has service=driveway |

---

## 4. Version 1 to Version 2 Differences

Comparing `data/labels/seattle/seattle_roads_labeled.geojson` (v1) vs `data/labels/seattle/seattle_roads_labeled_v2.geojson` (v2):

| `road_class` | v1 Count | v2 Count | Net Delta |
|---|---:|---:|---:|
| **highway** | 1,674 | 1,444 | -230 |
| **service_road** | 9,039 | 9,039 | 0 |
| **ambiguous** | 30,839 | 31,069 | +230 |

**Total features whose `road_class` changed (v1 → v2):** `230`

| v1 Class | v2 Class | OSM `highway` | `osm_service_subtype` | v2 Rule | Features |
|---|---|---|---|---|---:|
| `highway` | `ambiguous` | `trunk` | `<none>` | `osm_trunk:trunk` | 221 |
| `highway` | `ambiguous` | `trunk_link` | `<none>` | `osm_trunk:trunk_link` | 8 |
| `highway` | `ambiguous` | `trunk` | `driveway` | `conflict:highway_with_service_subtype` | 1 |

---

## 5. Source Reconciliation & Integrity Verification

- **Feature count matches source (`41,552`):** `True` (`41,552`)
- **Exact `osm_id` order & set match with source:** `True`
- **Exact geometry equality with source (`tol=1e-7 deg`):** `True`
- **Invalid / empty geometries:** `0` invalid, `0` empty
- **Null `road_class` count:** `0`
- **Preserved original columns (11):** `osm_id, name, highway, waterway, aerialway, barrier, man_made, railway, z_order, other_tags, geometry`
- **Added v2 columns (8):** `road_class`, `label_rule`, `label_reason`, `osm_service_subtype`, `osm_access`, `osm_maxspeed`, `osm_lanes`, `osm_oneway`
