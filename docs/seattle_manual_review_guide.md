# Human-Review Guide: Seattle GNSS Trajectory Sample (`v2`)

**Target File to Review:** `data/labels/seattle/amazon_gnss_manual_review_sample_v2.csv` (`200` rows)  
**Companion Report:** `reports/amazon_gnss_manual_review_sample_v2_report.md`

> [!IMPORTANT]
> **Make a working copy before editing** if you want to keep the original blank template intact (for example, `amazon_gnss_manual_review_sample_v2_reviewed.csv`), or edit only the `human_review_label` and `reviewer_notes` columns. Never modify coordinate, identifier, or prior columns.

---

## 1. Purpose & Important Sampling Caveat

This 200-row CSV is a **stratified diagnostic review sample** intentionally enriched with edge cases:
- `highway_nominal` (`48` rows)
- `ambiguous_nominal` (`48` rows)
- `low_conf_or_high_snap` (`48` rows)
- `service_road_nominal` (`36` rows)
- `ref_prec_disagreement` (`20` rows)

**Do NOT use counts from this 200-row sample to estimate dataset-wide class proportions.** In the full 306,214-epoch Seattle dataset, OSM priors are `86.5%` `ambiguous`, `11.3–11.4%` `highway`, and `2.1–2.2%` `service_road`. This sample deliberately over-represents `highway`, `service_road`, disagreements, and low-confidence epochs so you can inspect all major regimes and error modes.

---

## 2. Step-by-Step QGIS Instructions

### Step 1 — Load Independent Basemap Imagery (Not OSM Alone)
1. Open **QGIS** (3.x).
2. Load an **independent aerial/satellite imagery layer** before inspecting points:
   - In the **Browser** panel → **XYZ Tiles**, add or double-click a high-resolution aerial basemap such as **Esri World Imagery** (`https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}`), **Google Satellite**, or King County / WA State orthophotos.
   - *(Optional)* Also load **OpenStreetMap** or `data/labels/seattle/seattle_roads_labeled_v2.geojson` **below** the points only for spatial context—never as proof of the ground-truth label.

### Step 2 — Load the Review CSV as a Point Layer
1. In the top menu, select **Layer → Add Layer → Add Delimited Text Layer…** (`Ctrl+Shift+T`).
2. Under **File name**, browse to `E:\GNSS\data\labels\seattle\amazon_gnss_manual_review_sample_v2.csv`.
3. Under **File Format**, select **CSV (comma separated values)**.
4. Under **Record and Fields Options**:
   - Check **First record has field names**.
   - Check **Detect field types**.
5. Under **Geometry Definition**:
   - Select **Point coordinates**.
   - Set **X field** = `lon_deg`.
   - Set **Y field** = `lat_deg`.
   - Set **Geometry CRS** = `EPSG:4326 - WGS 84`.
6. Click **Add**, then **Close**.
7. *(Recommended)* In **Layer Properties → Symbology**, style points by `sample_stratum` or `stream`, and enable **Labels** using `review_id` (`REV_0001`–`REV_0200`) so each point is easy to locate.
8. *(Optional context)* To see where a vehicle came from and went next, you can also load `data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv` (`ref_lon_deg`/`ref_lat_deg`) as a thin reference track underneath—useful for overpasses vs. surface streets.

### Step 3 — Inspect Each Point Against Independent Evidence
1. Open the **Attribute Table** (`F6`) of the loaded CSV layer (or open the working copy CSV in Excel/LibreOffice alongside QGIS).
2. For each row (`REV_0001` to `REV_0200`):
   - Click the row number in QGIS and press **Zoom Map to the Selected Rows** (`Ctrl+J`).
   - Zoom in to `1:500` – `1:1,500` over the aerial imagery.
   - Check **physical road structure** and **context**:
     - Is the point on a grade-separated, controlled-access freeway mainline or interchange ramp?
     - Is it on a parallel frontage road, alley, or dedicated access/service lane?
     - Check `cog_deg` (heading in degrees clockwise from North: `0°=N`, `90°=E`, `180°=S`, `270°=W`) and `sog_mps` (speed in m/s; multiply by `2.237` for mph or `3.6` for km/h) when a point sits near a **bridge/overpass** or parallel carriageway, to determine which level/carriageway the vehicle is traveling along.
     - If aerial imagery is shadowed, tree-covered, or visually unclear, cross-check with **street-level imagery** (e.g., Mapillary, Bing Streetside, or Google Street View at `(lat_deg, lon_deg)`).

> [!CAUTION]
> **Anti-Circularity Rule:** Do **NOT** look at `prior_road_class`, `prior_label_rule`, `matched_highway`, or `osm_service_subtype` to decide `human_review_label`. Those fields are OSM-derived priors under audit—using them as proof creates circular validation. Evaluate the physical road from independent imagery, street-level photos, and vehicle motion context first.

### Step 4 — Record Your Review
Because QGIS's Delimited Text provider is read-only for CSV files, record `human_review_label` and `reviewer_notes` in a spreadsheet editor (or export/save the edited table as CSV from QGIS):
1. Fill `human_review_label` with **exactly one** of the three allowed lowercase strings:
   - `highway`
   - `service_road`
   - `ambiguous`
2. Fill `reviewer_notes` with a brief justification citing the evidence (e.g., `"I-5 mainline southbound, 4 lanes, barrier-separated; imagery + cog=182 deg"` or `"Tree canopy obscures ramp vs frontage road; marked ambiguous"`).

---

## 3. Conservative 3-Class Labeling Rubric

Apply this conservative rubric strictly. **Whenever the road's function cannot be verified with high confidence, choose `ambiguous`.**

### Class 1: `highway`
Assign `highway` **only** when independent visual evidence confirms the point is on a **controlled-access, grade-separated highway facility**:
- Multi-lane divided freeway mainline (`I-5`, `I-90`, `I-405`, `SR 520`, `SR 99` tunnel/grade-separated expressway) with jersey barriers/medians and no at-grade driveway/crosswalk access.
- Dedicated freeway **on-ramps, off-ramps, or collector-distributor lanes** clearly attached to the controlled-access interchange (note: note `"motorway ramp"` in `reviewer_notes` so ramp vs. mainline performance can be analyzed separately later).

### Class 2: `service_road`
Assign `service_road` **only** when independent visual evidence confirms the point is on a **through-capable frontage road, parallel service road, or public alley/access lane**:
- A parallel frontage or auxiliary access road running alongside a highway/arterial to provide property or local access.
- A named or clearly identifiable public alley or logistics/service roadway carrying vehicle circulation outside private parking stalls.
- *(Be careful with driveways and parking-lot aisles)*: If the point lies inside a **parking lot aisle**, **private driveway**, **loading dock apron**, or **drive-through lane**, do **not** label it `service_road` under this conservative rubric—assign **`ambiguous`** and note `"parking_aisle"` / `"driveway"` in `reviewer_notes`.

### Class 3: `ambiguous` (Default When Uncertain)
Assign `ambiguous` in **all** of the following cases:
1. **Surface arterials, collectors, and local residential streets** (at-grade city avenues/boulevards with traffic signals, crosswalks, street parking, or driveways—neither controlled-access highway nor service road).
2. **Off-street private access paths** (`driveway`, `parking_aisle`, `drive-through`, loading yard, ferry dock apron).
3. **Unverifiable location or grade-level ambiguity:**
   - Point falls between a highway and an adjacent frontage/surface road within GPS scatter (`snap_distance_m` large or overpass/underpass overlap) and `cog_deg`/`sog_mps` + imagery cannot definitively resolve which road the vehicle is on.
   - Imagery is occluded (bridge deck, tunnel, heavy tree canopy, cloud/building shadow) or outdated relative to construction.
   - Precision GNSS position drifted onto a nearby road (`stream = precision` with large offset from the true path) so the point's coordinate does not clearly sit on one identifiable road—record both what the coordinate overlays and that it appears offset in `reviewer_notes`.

---

## 4. Quick Reference: Key Review Columns

| Column | Role During Review |
|---|---|
| `review_id` | Unique ID (`REV_0001`–`REV_0200`) |
| `lon_deg`, `lat_deg` | Point coordinates (`X`, `Y` in `EPSG:4326`) |
| `stream` | `reference` or `precision` receiver stream |
| `trajectory_id`, `gps_tow_sec` | Session & timestamp (`10 Hz` epoch time) |
| `sog_mps`, `cog_deg` | Speed (m/s) and heading (deg clockwise from North) for overpass/direction disambiguation |
| `sample_stratum` | Why this row was sampled (nominal vs. low-conf/high-snap vs. disagreement) |
| `prior_road_class`, `matched_highway` | **Do NOT use as proof** — OSM-derived prior only |
| `human_review_label` | **Your entry:** `highway`, `service_road`, or `ambiguous` |
| `reviewer_notes` | **Your entry:** Visual evidence source, overpass/ramp notes, or uncertainty reason |
