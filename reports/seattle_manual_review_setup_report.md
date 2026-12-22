# Seattle Manual-Review Workflow Setup Report (v1)

**Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Generated:** 2026-12-07 16:35 UTC  
**Working Review Copy Created:** `data/labels/seattle/seattle_human_review_working_v1.csv` (`120` rows × `54` cols)  
**Original Queue CSV (Preserved Untouched):** `data/labels/seattle/seattle_human_review_queue_v1.csv` (`120` rows, `0` human-verified)  

> [!IMPORTANT]
> **Environment & Unverified Status:** QGIS is **not** currently installed on this machine, and **no** local Seattle aerial orthophoto raster tiles exist on disk. Per project rules, no software was installed, no classifier was trained, and **all `120` `human_review_label` cells remain strictly blank (`review_status = needs_review`)**.

---

## 1. Environment & Asset Inspection Summary

### Software & GIS Tooling Check
- **QGIS Installation:** **Not detected** (`shutil.which("qgis" / "qgis-bin" / "qgis-ltr-bin") -> None`; no folders matching `C:\Program Files\*QGIS*`, `C:\OSGeo4W*`, `%LOCALAPPDATA%\Programs\*QGIS*`, or `%APPDATA%\QGIS*`; `0` QGIS/OSGeo entries in Windows `HKLM`/`HKCU` Uninstall registry keys).
- **Available Python Stack (`.venv`):** `pandas`, `geopandas`, `shapely`, `pyogrio`, `pyproj`, `numpy`, `matplotlib` (used only for CSV/GeoJSON preparation; no new software was installed).

### Local Data & Imagery Check (`E:\GNSS\data\`)
- **Available Vector & Telemetry Files:**
  - `data/labels/seattle/seattle_human_review_working_v1.csv` — Working copy for human entry (`SHA-256` identical to untouched `seattle_human_review_queue_v1.csv`, `145,004` bytes).
  - `data/labels/seattle/seattle_roads_labeled_v2.geojson` — `41,552` Seattle OSM road geometries (`osm_id`, `highway`, `name`, `road_class`, `osm_service_subtype`).
  - `data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv` — `306,214` continuous `10 Hz` precision & reference GNSS epochs (`prec_lon_deg`/`prec_lat_deg`, `ref_lon_deg`/`ref_lat_deg`) for path/overpass context.
  - `data/labels/seattle/amazon_gnss_manual_review_layer_v2.gpkg` — Earlier `200`-row v2 review GeoPackage.
- **Missing Imagery / External Dependencies:**
  - **No Seattle aerial imagery tiles (`.tif`, `.tiff`, `.jp2`, `.mbtiles`) exist locally.** The only `.tif` file in the repository (`data/raw/ngsim/US-101-LosAngeles-CA/.../LA-UniversalStudios.tif`) covers Los Angeles US-101, not Seattle.
  - Viewing overhead satellite/orthophoto imagery or street-level photos (e.g., Esri World Imagery XYZ tiles in QGIS, King County / WA State orthophotos, Bing Streetside, Mapillary, or Google Street View) requires **internet access** either inside QGIS (once installed with your approval) or in a web browser via each row's `osm_map_url` / `osm_way_url`.

---

## 2. Files Inspected and Created

### Inspected (Preserved Unchanged)
- `data/labels/seattle/seattle_human_review_queue_v1.csv` (`120` unique `matched_osm_id`s: `50` `highway`, `26` `service_road`, `44` `ambiguous` OSM priors; `0` human-verified)
- `reports/seattle_human_review_queue_report.md` & `scripts/prepare_seattle_human_review_queue.py`
- `data/labels/seattle/seattle_roads_labeled_v2.geojson` & `data/labels/seattle/amazon_gnss_trajectory_labels_v2.csv`
- `docs/seattle_manual_review_guide.md`

### Created
- **`data/labels/seattle/seattle_human_review_working_v1.csv`** — Unedited working copy (`120` rows, blank `human_review_label`, `verification_source`, `reviewer_notes`, and `review_status = needs_review`).
- **`reports/seattle_manual_review_setup_report.md`** — This setup & beginner review guide.

---

## 3. How to Start Manual Review (Beginner-Friendly Workflow)

### Choosing Your Inspection Setup
- **Option A (Recommended once QGIS is installed with your permission):** Install **QGIS LTR** (Windows installer) so you can overlay the points, OSM road geometry polylines, continuous GNSS trajectory tracks, and high-resolution aerial XYZ imagery on one screen.
- **Option B (No install required — works today):** Open `data/labels/seattle/seattle_human_review_working_v1.csv` in Excel or LibreOffice Calc, filter `review_priority_tier == P1_service_road_candidate`, copy or click `osm_map_url` and `osm_way_url` in your browser, cross-check independent satellite & street-level imagery at `(prec_lat_deg, prec_lon_deg)`, and enter your review directly in the spreadsheet.

### Loading the Working CSV & Road Network into QGIS
1. **Add an Aerial Basemap:** In the QGIS **Browser** panel → **XYZ Tiles**, add an independent satellite/orthophoto layer (for example, Esri World Imagery or King County / WA State orthophotos—never rely on the base OSM map style alone).
2. **Load Road Polylines:** **Layer → Add Layer → Add Vector Layer…** → select `E:\GNSS\data\labels\seattle\seattle_roads_labeled_v2.geojson`. Style lines lightly by `road_class` for visual context only (**never** use OSM tags as proof of your label).
3. **Load Candidate Points (Working Copy):**
   - **Layer → Add Layer → Add Delimited Text Layer…** (`Ctrl+Shift+T`)
   - File: `E:\GNSS\data\labels\seattle\seattle_human_review_working_v1.csv`
   - Format: **CSV**, check **First record has field names**
   - Geometry: **Point coordinates** → **X field** = `prec_lon_deg`, **Y field** = `prec_lat_deg`, **CRS** = `EPSG:4326 - WGS 84` → Click **Add**.
   - Enable point labels using `queue_id` (`HRQ_0001`–`HRQ_0120`) and filter first to `"review_priority_tier" = 'P1_service_road_candidate'` (`26` rows).
4. *(Optional Overpass Context)* Load `E:\GNSS\data\processed\amazon_gnss\amazon_gnss_all_trajectories.csv` with `prec_lon_deg` / `prec_lat_deg` (or `ref_lon_deg` / `ref_lat_deg`) as thin track dots underneath so you can see where the vehicle approached from and exited to around bridges and ramps.

### Recording Your Review Decisions
Because QGIS loads CSV delimited text layers as read-only, keep `seattle_human_review_working_v1.csv` open in Excel/LibreOffice (or export from QGIS cleanly after edits) and populate these exact 4 preserved columns:

1. **`human_review_label`** — Enter strictly one lowercase value:
   - **`highway`**: Controlled-access freeway mainline (`I-5`, `I-90`, `SR 520`, `SR 99`) or dedicated freeway interchange on/off-ramp (`motorway_link`).
   - **`service_road`**: Road providing local access or service alongside a main road (through-capable parallel frontage road or public access alley). *Do not force parking aisles, private driveways, or surface city arterials into `service_road`.*
   - **`ambiguous`**: Cannot confidently determine road category (e.g., surface city arterial/residential street, off-street parking aisle/driveway, heavy tree canopy, tunnel lid, or unclear boundary).
   - **`excluded`**: Invalid, irrelevant, or unsuitable candidate (for example, severe GNSS drift/snap mismatch where high-speed freeway travel was matched onto an adjacent park-and-ride or side service lane).
2. **`verification_source`** — Record the actual evidence you inspected (e.g., `Esri World Imagery + Google Street View`, `King County Orthophoto + Mapillary`).
3. **`reviewer_notes`** — Record a short visual reason (e.g., `"Through-capable commercial alley between buildings; street-level sign visible"` or `"GNSS speed 25.9 m/s on I-5 express corridor; excluded park-and-ride mismatch"`).
4. **`review_status`** — Change `needs_review` to **`reviewed`** (leave any skipped/unverified row as blank `human_review_label` + `needs_review`).

> [!CAUTION]
> **Strictly Forbidden Shortcuts:** Never copy `prior_auto_review_label` into `human_review_label`, never auto-approve `osm_prior_road_class`, and never guess when aerial or street-level imagery is unclear—use `ambiguous` or `excluded`.

---

## 4. Priority Inspection Order (`26` Service-Road Candidates First)

Start with **`P1_service_road_candidate` (`HRQ_0001`–`HRQ_0026`)**, which covers all `26` unique `service_road`-prior OSM IDs across `7` `1.5 km` corridor zones:
- **Seattle Pioneer Square (`HRQ_0001`–`HRQ_0002`):** `News Lane` alleys (`1070101854`, `1070101856`).
- **South Lake Union / Belltown (`HRQ_0003`–`HRQ_0008`):** `6` unnamed service/alley segments; note `HRQ_0004`–`HRQ_0006` have `prec_snap_dist_m` around `48–50 m`, so check whether the vehicle was actually on an adjacent arterial.
- **Green Lake / I-5 Corridor (`HRQ_0009`–`HRQ_0018`):** `10` unnamed service segments—**pay special attention to the 4 high-speed candidates below**.
- **Lake Forest Park / Bothell Way (`HRQ_0019`–`HRQ_0020`):** `2` separated service segments (`969690101`, `358217843`).
- **Bellevue Downtown / 105th Ave NE (`HRQ_0021`–`HRQ_0026`):** `6` segments including `105th Avenue Northeast` (`HRQ_0021`, `HRQ_0023`–`HRQ_0025`) and `108384166` (`HRQ_0026`).

Then continue to **`P2_offstreet_service_or_auto_service_check` (`HRQ_0027`–`HRQ_0043`, `17` rows)** to separate private driveways/parking aisles and audit the surface arterial conflicts (`HRQ_0035` `Roosevelt Way NE`, `HRQ_0043` `106th Ave NE`), followed by **`P3_ramp_connector_or_disagreement` (`29` rows)** and **`P4_highway_mainline_or_surface_baseline` (`48` rows)**.

### Special Watch-List: Four Green Lake / I-5 High-Speed Candidates

Both precision and reference GNSS streams recorded speeds of **`23.9–25.9 m/s` (`~53.5–57.9 mph`)** heading due south (`181°–183°`) with low reported horizontal error (`prec_ehpe_m = 0.04–0.06 m`), yet OSM matched them to `highway=service` segments adjacent to `I-5`:

| `queue_id` | `matched_osm_id` | `trajectory_id` | `gps_tow_sec` | `(prec_lat_deg, prec_lon_deg)` | Speed (`prec_sog_mps`) | Heading (`prec_cog_deg`) | Snap (`m`) | What to Check Visually |
|---|---|---|---:|---|---:|---:|---:|---|
| **`HRQ_0011`** | `958306660` | `trajectory_02` | `406815.0` | `(47.6761889, -122.3211513)` | **25.89 m/s** (~58 mph) | `183.48°` | `1.823` | Verify if point sits on I-5 transit/express ramp (`highway` vs wrong OSM tag) or mismatched onto adjacent Park & Ride bay (`excluded`) |
| **`HRQ_0016`** | `958306658` | `trajectory_04` | `242144.0` | `(47.6767786, -122.3211113)` | **23.93 m/s** (~54 mph) | `181.23°` | `2.581` | Same corridor as `HRQ_0011`; inspect lane alignment with I-5 mainline/express ramp vs side service road |
| **`HRQ_0017`** | `958306669` | `trajectory_04` | `242145.0` | `(47.6765628, -122.3211223)` | **24.09 m/s** (~54 mph) | `182.08°` | `0.153` | 1 s after `HRQ_0016`; check elevated ramp/express carriageway vs surface service access |
| **`HRQ_0018`** | `958306670` | `trajectory_04` | `242146.0` | `(47.6763455, -122.3211398)` | **24.26 m/s** (~54 mph) | `183.28°` | `1.044` | 1 s after `HRQ_0017`; confirm consistent carriageway classification across `HRQ_0016`–`HRQ_0018` |

---

## 5. Next Steps After Manual Verification

1. Save your completed edits in `data/labels/seattle/seattle_human_review_working_v1.csv` (keeping `seattle_human_review_queue_v1.csv` untouched).
2. Run a human-review validation check on `seattle_human_review_working_v1.csv` to verify zero blank labels on reviewed rows, zero invalid classes, preserved `matched_osm_id` & `(trajectory_id, gps_week, gps_tow_sec)` keys, and updated `highway` / `service_road` / `ambiguous` / `excluded` counts per `corridor_zone_id`.
3. Filter strictly to verified **`highway`** and **`service_road`** `human_review_label` rows (excluding `ambiguous` and `excluded`), join `1:1` to `data/processed/amazon_gnss/amazon_gnss_features_v2.csv` (`33` GNSS-only features), and check whether enough independent `service_road` corridors remain for corridor-disjoint (`corridor_zone_id`) and road-disjoint (`matched_osm_id`) model training and evaluation.
