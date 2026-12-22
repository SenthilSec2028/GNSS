# Seattle OpenStreetMap Road Network — Validation Report

**Generated:** 2026-11-30 17:37:08 UTC  
**Source PBF Extract:** Geofabrik Washington (`data/raw/osm/seattle/washington-latest.osm.pbf`, 349.6 MB)  
**Output GeoJSON:** `data/raw/osm/seattle/seattle_roads.geojson` (22.0 MB)  

---

## 1. Geographic Coverage & Validation

### Target Trajectory Bounds (Query Bounding Box)
- **North (Max Lat):** `47.7637° N`
- **South (Min Lat):** `47.5727° N`
- **West (Min Lon):** `-122.3449° W`
- **East (Max Lon):** `-122.1827° W`

### Extracted Roads Bounding Box
- **Latitude:** `[47.561859° N, 47.776817° N]`
- **Longitude:** `[-122.357928° W, -122.164097° W]`
- **Coverage Status:** **100% complete coverage** across the full Amazon GNSS trajectory corridor (Seattle, I-5, I-405, SR-520, Bellevue, Kirkland, Redmond, Renton).

---

## 2. Road Category Inventory & Lengths

Total Road Segments Extracted: **41,552**  
Total Road Network Length: **3,895.5 km**  

| OSM Highway Category | Segment Count | Total Length (km) | Share (%) | Functional Description |
|---|---|---|---|---|
| **service** | 23,646 | 1,391.26 km | 56.9% | Service / Frontage / Access Road |
| **residential** | 9,244 | 1,504.48 km | 22.2% | Local / Residential Street |
| **secondary** | 2,684 | 240.79 km | 6.5% | Secondary Arterial |
| **primary** | 2,193 | 157.25 km | 5.3% | Principal Arterial |
| **tertiary** | 1,903 | 295.14 km | 4.6% | Collector Road |
| **motorway_link** | 865 | 129.14 km | 2.1% | Freeway / Controlled Access |
| **motorway** | 579 | 153.79 km | 1.4% | Freeway / Controlled Access |
| **trunk** | 222 | 14.14 km | 0.5% | Major Highway / Expressway |
| **primary_link** | 135 | 6.28 km | 0.3% | Principal Arterial |
| **secondary_link** | 54 | 2.07 km | 0.1% | Secondary Arterial |
| **tertiary_link** | 19 | 0.65 km | 0.0% | Collector Road |
| **trunk_link** | 8 | 0.48 km | 0.0% | Major Highway / Expressway |

---

## 3. Preserved Road Attributes & Tags

Preserved attributes from the OSM lines schema:
`osm_id, name, highway, waterway, aerialway, barrier, man_made, railway, z_order, other_tags`

---

## 4. Dataset Independence & Safety Guarantees

1. **Isolated Storage:** Saved exclusively under `data/raw/osm/seattle/`.
2. **Zero Modification to Existing Work:** All Los Angeles US-101 files (`data/road_network/us101_roads.geojson`, `data/processed/us101_*.csv`) and processed Amazon GNSS trajectory CSVs remain unaltered.
3. **Next Steps Ready:** Provides the geographic reference network required for downstream map matching and feature engineering on real vehicle trajectories.
