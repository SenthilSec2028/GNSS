# Seattle Manual-Review Package — Final Integrity Report

**Generated:** 2026-12-03 18:02:41 UTC  

> **Methodological Reminder:** `auto_review_label` (automated Esri imagery assessment) and `prior_road_class` (OSM-derived prior) are strictly separated from human-verified labels. All `human_review_label` and `reviewer_notes` fields remain **200 / 200 blank**.

---

## 1. Programmatic Integrity Checks

| Check | Result | Details |
|---|---|---|
| **200 Rows Present Across All Files** | **PASS** | Blank=`200`, Auto=`200`, GPKG=`200`, Working CSV=`200` |
| **Exact `review_id` Preservation** | **PASS** | `REV_0001`–`REV_0200` identical across all 4 files |
| **`trajectory_id` & `stream` Preservation** | **PASS** | Exact 1:1 match across all 200 rows |
| **Coordinate & CRS Preservation** | **PASS** | `lat_deg`/`lon_deg` and GPKG point `(x, y)` match within `1e-12 deg`; GPKG CRS = `EPSG:4326` |
| **Human-Review Fields Remain Blank** | **PASS** | `200 / 200` blank `human_review_label` and `reviewer_notes` across all files |
| **Reconciliation with v2 Trajectory Table** | **PASS** | All `190` unique `(trajectory_id, gps_week, gps_tow_sec)` keys exist in `amazon_gnss_trajectory_labels_v2.csv` (`306,214` rows) |

---

## 2. Package Counts Summary

- **`auto_review_label`:** `ambiguous`: `141`, `highway`: `45`, `service_road`: `14`
- **`prior_road_class`:** `ambiguous`: `76`, `highway`: `72`, `service_road`: `52`
- **`review_priority`:** `P1_conflict_with_prior`: `72`, `P2_service_road_check`: `11`, `P3_low_conf_or_overpass_tunnel`: `18`, `P4_medium_conf_or_disagreement`: `11`, `P5_standard_agreement`: `88`

---

## 3. Package File Inventory & Preservation Checksums

| Role | File Path | Size (bytes) | Last Modified (UTC) | SHA-256 (prefix) |
|---|---|---:|---|---|
| Existing Blank Sample CSV | `data/labels/seattle/amazon_gnss_manual_review_sample_v2.csv` | 61,293 | 2026-12-03 17:32:50 | `cfe9519925d17665...` |
| Existing Auto-Review CSV | `data/labels/seattle/amazon_gnss_manual_review_sample_v2_auto_review.csv` | 80,480 | 2026-12-03 17:51:36 | `3ee2c9e5aed29e68...` |
| Existing QGIS GeoPackage | `data/labels/seattle/amazon_gnss_manual_review_layer_v2.gpkg` | 204,800 | 2026-12-03 17:59:12 | `886af534d732a991...` |
| Existing Trajectory Labels v2 CSV | `data/labels/seattle/amazon_gnss_trajectory_labels_v2.csv` | 198,122,617 | 2026-12-03 17:28:54 | `fdd74b1be43cf79a...` |
| New Working CSV | `data/labels/seattle/amazon_gnss_manual_review_sample_v2_working.csv` | 83,666 | 2026-12-03 18:02:42 | `bffcce85a387ce7d...` |
| New QGIS Package Guide | `data/labels/seattle/README_QGIS_REVIEW_PACKAGE.md` | 3,425 | 2026-12-03 18:02:42 | `f2be08810dd9cb2a...` |
| New Priority Summary | `data/labels/seattle/seattle_manual_review_priority_summary_v2.md` | 24,426 | 2026-12-03 18:02:42 | `9fda303fb30c5f4b...` |
