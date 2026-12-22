# Seattle Road-Label Dataset Mapping Report

**Generated:** 2026-12-03 17:07:06 UTC  
**Source GeoJSON (Unmodified):** `data/raw/osm/seattle/seattle_roads.geojson`  
**Labeled Output GeoJSON:** `data/labels/seattle/seattle_roads_labeled.geojson`  
**CRS:** `EPSG:4326` (Geometry 100% preserved)  

---

## 1. 3-Class Mapping Summary

Total Road Features: **41,552**  
Total Network Length: **3,895.46 km**  

| `road_class` | Feature Count | Share (%) | Total Length (km) | Mapping Definition |
|---|---:|---:|---:|---|
| **highway** | 1,674 | 4.03% | 297.54 km | `motorway`, `motorway_link`, `trunk`, `trunk_link` |
| **service_road** | 9,039 | 21.75% | 684.06 km | `highway=service` with `service` tag unspecified or `alley` |
| **ambiguous** | 30,839 | 74.22% | 2,913.86 km | Surface arterials/collectors/residential + off-street `service` subtypes (`driveway`, `parking_aisle`, `drive-through`, `emergency_access`, `slipway`) |

---

## 2. Breakdown by Mapping Rule (`label_rule`)

| `road_class` | `label_rule` | Feature Count | Length (km) |
|---|---|---:|---:|
| `ambiguous` | `osm_service_offstreet:driveway` | 9,367 | 382.19 |
| `ambiguous` | `osm_surface:residential` | 9,244 | 1,504.48 |
| `ambiguous` | `osm_service_offstreet:parking_aisle` | 4,911 | 315.29 |
| `ambiguous` | `osm_surface:secondary` | 2,684 | 240.79 |
| `ambiguous` | `osm_surface:primary` | 2,193 | 157.25 |
| `ambiguous` | `osm_surface:tertiary` | 1,903 | 295.14 |
| `ambiguous` | `osm_service_offstreet:drive-through` | 303 | 8.54 |
| `ambiguous` | `osm_surface:primary_link` | 135 | 6.28 |
| `ambiguous` | `osm_surface:secondary_link` | 54 | 2.07 |
| `ambiguous` | `osm_service_offstreet:emergency_access` | 24 | 1.12 |
| `ambiguous` | `osm_surface:tertiary_link` | 19 | 0.65 |
| `ambiguous` | `osm_service_offstreet:slipway` | 2 | 0.06 |
| `highway` | `osm_highway:motorway_link` | 865 | 129.14 |
| `highway` | `osm_highway:motorway` | 579 | 153.79 |
| `highway` | `osm_highway:trunk` | 222 | 14.14 |
| `highway` | `osm_highway:trunk_link` | 8 | 0.48 |
| `service_road` | `osm_service_general:unspecified` | 7,912 | 502.18 |
| `service_road` | `osm_service_through:alley` | 1,127 | 181.88 |

---

## 3. OSM `highway` Category Cross-Tabulation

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
trunk               222             0          0
trunk_link            8             0          0
```

---

## 4. Schema & Integrity Verification

- **Preserved Original Columns (11):** `osm_id, name, highway, waterway, aerialway, barrier, man_made, railway, z_order, other_tags, geometry`
- **Added Columns (7):** `road_class`, `label_rule`, `osm_service_subtype`, `osm_access`, `osm_maxspeed`, `osm_lanes`, `osm_oneway`
- **Invalid / Empty Geometries:** `0` invalid, `0` empty
- **Null `road_class`:** `0`
- **Isolation Guarantee:** Source files under `data/raw/osm/seattle/`, processed trajectory datasets under `data/processed/`, and prior evaluation reports remain untouched.
