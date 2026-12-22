# Local Browser Manual-Review Tool & Validation Report

**Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Generated:** `2026-12-11`  
**Application Script:** `app/manual_review_app.py`  
**Read-Only Source Input:** `data/labels/seattle/seattle_human_review_working_v1.csv` (`120` rows × `54` cols)  
**Separate Review Output CSV:** `data/labels/seattle/seattle_human_review_decisions_v1.csv` (`120` rows × `54` cols, initially blank)  

> [!IMPORTANT]
> **Human-Label Integrity & Environment Note:**
> - **Zero machine learning models were trained** and **zero labels were automatically assigned** (`0` of `120` reviewed; `prior_auto_review_label` and `osm_prior_road_class` are never copied into `human_review_label`).
> - Built using already-installed `.venv` dependencies (`pandas`, `geopandas`, `shapely`, and Python stdlib `http.server`) plus an embedded interactive **Leaflet** map (`Esri World Imagery` + `OpenStreetMap`), keeping `pyproject.toml` and `uv.lock` untouched and without installing QGIS or adding packages.

---

## 1. Files Created & Preserved

### New Files Created
1. **`app/manual_review_app.py`** — Local HTTP server + single-page Leaflet/HTML review workbench (`http://127.0.0.1:8501`).
2. **`data/labels/seattle/seattle_human_review_decisions_v1.csv`** — Separate working output CSV initialized cleanly from `seattle_human_review_working_v1.csv` (`120` rows, `54` preserved columns, `SHA-256` prefix `a66834644ae910dd` while unreviewed).
3. **`reports/browser_manual_review_tool_report.md`** — This documentation and verification report.

### Preserved Existing Files (Verified Untouched)
- `data/labels/seattle/seattle_human_review_queue_v1.csv` (`145,004` bytes, `SHA-256` prefix `a66834644ae910dd`, `0` edits)
- `data/labels/seattle/seattle_human_review_working_v1.csv` (`145,004` bytes, `SHA-256` prefix `a66834644ae910dd`, `0` edits)
- `data/labels/seattle/seattle_roads_labeled_v2.geojson`, `data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv`, `scripts/*`, `reports/seattle_*`, `pyproject.toml`, and `uv.lock`.

---

## 2. Exact Launch Commands

Run from `E:\GNSS` in PowerShell / Windows Terminal:

```powershell
uv run python app/manual_review_app.py
```

Wait ~3 seconds until the terminal prints:
```text
Manual-review server listening at http://127.0.0.1:8501 (Press Ctrl+C to stop)
```
Your default browser will open `http://127.0.0.1:8501` automatically (if not, open `http://127.0.0.1:8501` manually). Press `Ctrl+C` in the terminal when finished; saved progress in `data/labels/seattle/seattle_human_review_decisions_v1.csv` resumes automatically on the next launch.

*(Optional CLI flags: `--port 8502`, `--no-browser`, `--init-only`, `--output-csv <custom_new_path.csv>`.)*

---

## 3. Implemented Review Features

1. **Priority-First Queue (`26` `P1` Service Roads First):** Opens filtered by default to `P1_service_road_candidate` (`HRQ_0001`–`HRQ_0026`), followed by `P2` (`17`), `P3` (`29`), and `P4` (`48`), with status/search filters and **Next Unreviewed** navigation.
2. **Candidate Details & OSM Links:** Displays `queue_id`, `matched_osm_id`, `road_role_category`, OSM tags (`osm_highway`, `osm_name`, `osm_ref`, `osm_service_subtype`, `osm_oneway`, `osm_lanes`, `osm_maxspeed`, `osm_access`, `osm_bridge`, `osm_tunnel`), `prec_lat_deg`/`prec_lon_deg`, speed (`m/s` + `mph`), heading (`prec_cog_deg`), `prec_ehpe_m` / snap quality, `corridor_context_label`, `nearby_roads_within_75m`, and clickable `osm_way_url` / `osm_map_url` links.
3. **Interactive Map (`Leaflet`):**
   - Switchable **Esri Aerial Imagery** and **OpenStreetMap** basemaps (requires browser internet for basemap tiles; all vector overlays render locally offline too).
   - Red precision GNSS point + `prec_ehpe_m` error circle + heading vector (`prec_cog_deg`).
   - Cyan highlighted matched OSM road geometry (`matched_geojson` from `seattle_roads_labeled_v2.geojson`).
   - Nearby road geometries within `~120 m` color-coded by unverified OSM prior (`highway`, `service_road`, other) with attribute popups.
   - Dashed purple precision GNSS approach/exit track (`±15 s` at `1 Hz` from `amazon_gnss_all_trajectories.csv`).
4. **Green Lake / I-5 High-Speed Watch-List:** Filters directly to `HRQ_0011`, `HRQ_0016`, `HRQ_0017`, `HRQ_0018` (`23.93–25.89 m/s` next to `I-5`) and displays a dedicated inspection warning banner when viewing any of those four rows.
5. **Clear Separation & Safe Persistence:** Displays `osm_prior_road_class` and `prior_auto_review_label` strictly inside a dashed *"Unverified Reference (NOT Ground Truth)"* box. Human choices (`highway`, `service_road`, `ambiguous`, `excluded`) + `verification_source` + `reviewer_notes` save atomically via temp-file replace to `seattle_human_review_decisions_v1.csv`, leaving unreviewed rows blank (`review_status = needs_review`).

---

## 4. Validation Results (`PASS`)

All validation checks executed after the final edit to `app/manual_review_app.py`:

| Check | Outcome | Observed Result |
|---|---|---|
| Initialize separate decisions CSV (`--init-only`) | **PASS** | Created `seattle_human_review_decisions_v1.csv` (`120` rows × `54` cols, `0` reviewed) matching `seattle_human_review_working_v1.csv` (`SHA-256` `a66834644ae910dd`). |
| Protected overwrite guard (`queue_v1` / `working_v1`) | **PASS** | Refused both protected CSVs with `ValueError`. |
| Server startup & `GET /api/summary` | **PASS** | Server ready in `3.14 s`; returned `total=120`, `p1_total=26`, `reviewed=0`, first candidate `HRQ_0001`. |
| Browser HTML UI (`GET /`) | **PASS** | Returned `23,924`-byte Leaflet/workbench page (`HTTP 200`). |
| Map & watchlist payloads (`/api/candidate/...`) | **PASS** | Verified `HRQ_0001` and watchlist `HRQ_0011`, `HRQ_0016`, `HRQ_0017`, `HRQ_0018` all include matched geometry, nearby road context (`>= 1` feature), trajectory trace (`>= 2` pts), and `is_watchlist=True` for the four Green Lake rows. |
| Save, invalid-label guard, clear & resume (`POST /api/save`) | **PASS** | Verified valid save increments `reviewed=1` (`p1_reviewed=1`), invalid label returns `HTTP 400`, clearing restores blank + `needs_review`, and reloading `ReviewStore` resumes cleanly from saved CSV (verified in scratch CSV so project CSV stays `0` reviewed). |

---

## 5. Next Step

Run `uv run python app/manual_review_app.py`, review the `26` `P1_service_road_candidate` rows first (paying close attention to `HRQ_0011`, `HRQ_0016`, `HRQ_0017`, `HRQ_0018`), then inspect `P2`–`P4` as needed. Once your review in `data/labels/seattle/seattle_human_review_decisions_v1.csv` is saved, let me know so we can audit the completed human labels before preparing grouped model training data.
