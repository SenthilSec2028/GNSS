# Seattle GNSS Manual-Review Package — QGIS Quick Guide

**Package Contents (`data/labels/seattle/`):**
- **Spatial Layer (Read-Only Reference):** `amazon_gnss_manual_review_layer_v2.gpkg` (layer: `manual_review_points`, `200` points, `EPSG:4326`)
- **Working Review Sheet (Edit This File):** `amazon_gnss_manual_review_sample_v2_working.csv` (`200` rows; blank `human_review_label` and `reviewer_notes`)
- **Priority Checklist:** `seattle_manual_review_priority_summary_v2.md`
- **Integrity Report:** `reports/seattle_manual_review_package_integrity_report.md`

> **Important:** `auto_review_label` (preliminary Esri imagery assessment) and `prior_road_class` (OSM-derived prior) are **NOT** human-verified ground truth. Never use either field as proof when assigning `human_review_label`.

---

## 1. Open the GeoPackage in QGIS
1. Launch **QGIS** and load an **independent aerial basemap** first (**Browser → XYZ Tiles → Esri World Imagery** or **Google Satellite**).
2. Drag `amazon_gnss_manual_review_layer_v2.gpkg` onto the canvas (or **Layer → Add Layer → Add Vector Layer…**), select **`manual_review_points`**, and verify CRS is **`EPSG:4326`**.
3. Open **Layer Properties → Symbology → Categorized**, set **Value = `review_priority`**, click **Classify**, and color:
   - `P1_conflict_with_prior` (`72`) → **Red**
   - `P2_service_road_check` (`11`) → **Orange**
   - `P3_low_conf_or_overpass_tunnel` (`18`) → **Purple**
   - `P4_medium_conf_or_disagreement` (`11`) → **Yellow**
   - `P5_standard_agreement` (`88`) → **Green / Grey**
4. Under **Labels**, enable **Single Labels** on `review_id` (`REV_0001`–`REV_0200`).

---

## 2. Inspect Against Independent Imagery & Trajectory Context
1. *(Recommended for overpasses & tunnels)* Load `data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv` via **Add Delimited Text Layer** (`ref_lon_deg` as X, `ref_lat_deg` as Y, `EPSG:4326`) and use the **Points to Path** tool grouped by `trajectory_id` (ordered by `gps_tow_sec`) to show the continuous vehicle path underneath the review points.
2. Open the **Attribute Table (`F6`)** of `manual_review_points`, sort/filter by `review_priority` (`P1` first), select a row, and press **`Ctrl+J`** to zoom to `1:500`–`1:1,500`.
3. Evaluate using independent aerial imagery, street-level photos (Mapillary / Streetside / Street View), `sog_mps`, `cog_deg`, and continuous trajectory context:
   - **`highway`:** Visibly confirmed divided freeway mainline or controlled-access interchange ramp.
   - **`service_road`:** Visibly confirmed through-capable parallel frontage road or public alley.
   - **`ambiguous`:** Surface streets/arterials/residential roads, off-street driveways/parking aisles, occluded canopy/shadows, or any point whose road function/level cannot be verified confidently.

---

## 3. Record Your Decisions in the Working CSV
1. Open **`amazon_gnss_manual_review_sample_v2_working.csv`** in Excel, LibreOffice Calc, or a CSV editor alongside QGIS.
2. Match each point by **`review_id`** (`REV_0001`–`REV_0200`).
3. Fill **only** the last two columns:
   - `human_review_label`: `highway`, `service_road`, or `ambiguous`
   - `reviewer_notes`: concise note of the visual/trajectory evidence used
4. Save `amazon_gnss_manual_review_sample_v2_working.csv` as UTF-8 CSV without changing `review_id`, coordinates, or prior columns.
