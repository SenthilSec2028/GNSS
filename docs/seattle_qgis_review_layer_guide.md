# QGIS Guide: Using the Seattle GNSS Manual-Review Layer (`v2`)

**Master GeoPackage (Do Not Edit Directly):** `data/labels/seattle/amazon_gnss_manual_review_layer_v2.gpkg` (layer: `manual_review_points`, `200` points, `EPSG:4326`)

> [!IMPORTANT]
> `auto_review_label` (preliminary Esri imagery assessment) and `prior_road_class` (OSM-derived prior) are **NOT** verified ground truth. Do not treat either field as proof of the human label.

---

## 1. Create a Separate Working Copy First
Before opening QGIS for editing, duplicate the GeoPackage so the original remains untouched:
1. Copy `data\labels\seattle\amazon_gnss_manual_review_layer_v2.gpkg`
2. Paste as `data\labels\seattle\amazon_gnss_manual_review_layer_v2_working.gpkg`

*(Edit only `*_working.gpkg`.)*

---

## 2. Open the Layer & Independent Imagery in QGIS
1. Add an **independent aerial basemap** first: in **Browser → XYZ Tiles**, double-click **Esri World Imagery** or **Google Satellite** (plus optional Street View / Mapillary plugin for street-level checks).
2. Drag `amazon_gnss_manual_review_layer_v2_working.gpkg` onto the QGIS map canvas (or **Layer → Add Layer → Add Vector Layer…**) and select **`manual_review_points`**.
3. Confirm the layer CRS shows **`EPSG:4326`**.

---

## 3. Style Points by `review_priority`
1. Right-click **`manual_review_points` → Properties → Symbology**.
2. Change **Single Symbol** to **Categorized**.
3. Set **Value** = `review_priority`, click **Classify**, and assign clear colors:
   - `P1_conflict_with_prior` (`72` pts) → **Red** *(highest priority: imagery assessment conflicts with OSM prior)*
   - `P2_service_road_check` (`11` pts) → **Orange** *(confirm public service road / alley via street-level view)*
   - `P3_low_conf_or_overpass_tunnel` (`18` pts) → **Purple** *(shadows, tree canopy, overpasses, portals)*
   - `P4_medium_conf_or_disagreement` (`11` pts) → **Yellow** *(medium-confidence or Ref/Prec disagreement pairs)*
   - `P5_standard_agreement` (`88` pts) → **Green / Grey** *(high-confidence agreement; spot-check)*
4. Under **Labels**, enable **Single Labels** with **Value** = `review_id` (`REV_0001`–`REV_0200`).

---

## 4. Record Your Decisions Safely in the Working Copy
1. Select `manual_review_points` and press **`F6`** to open the **Attribute Table**.
2. Click **Toggle Editing Mode** (`Ctrl+E`, pencil icon).
3. Filter or sort by `review_priority` (`P1` first), click a row, and press **`Ctrl+J`** (**Zoom Map to the Selected Rows**).
4. Inspect independent imagery (and optional trajectory track context for tunnels/overpasses) and fill **only**:
   - `human_review_label`: `highway`, `service_road`, or `ambiguous` (use `ambiguous` whenever function cannot be verified)
   - `reviewer_notes`: brief visual evidence note
5. Click **Save Layer Edits** (`Ctrl+S`) frequently, then toggle editing off when finished.
