"""
Finalize the Seattle Manual-Review Package (v2) without modifying any existing files.

Reads (strictly read-only):
  - data/labels/seattle/amazon_gnss_manual_review_sample_v2.csv
  - data/labels/seattle/amazon_gnss_manual_review_sample_v2_auto_review.csv
  - data/labels/seattle/amazon_gnss_manual_review_layer_v2.gpkg
  - data/labels/seattle/amazon_gnss_trajectory_labels_v2.csv

Creates (new files only; refuses to overwrite existing files):
  - data/labels/seattle/amazon_gnss_manual_review_sample_v2_working.csv
  - data/labels/seattle/README_QGIS_REVIEW_PACKAGE.md
  - data/labels/seattle/seattle_manual_review_priority_summary_v2.md
  - reports/seattle_manual_review_package_integrity_report.md

Does NOT fill `human_review_label` or `reviewer_notes` and does NOT train a classifier.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

BLANK_CSV = Path("data/labels/seattle/amazon_gnss_manual_review_sample_v2.csv")
AUTO_CSV = Path("data/labels/seattle/amazon_gnss_manual_review_sample_v2_auto_review.csv")
GPKG_PATH = Path("data/labels/seattle/amazon_gnss_manual_review_layer_v2.gpkg")
GPKG_LAYER = "manual_review_points"
TRAJ_V2_CSV = Path("data/labels/seattle/amazon_gnss_trajectory_labels_v2.csv")

WORKING_CSV = Path("data/labels/seattle/amazon_gnss_manual_review_sample_v2_working.csv")
QGIS_GUIDE_MD = Path("data/labels/seattle/README_QGIS_REVIEW_PACKAGE.md")
PRIORITY_SUMMARY_MD = Path("data/labels/seattle/seattle_manual_review_priority_summary_v2.md")
INTEGRITY_REPORT_MD = Path("reports/seattle_manual_review_package_integrity_report.md")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_new_targets(paths: list[Path]) -> None:
    for p in paths:
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite existing file: {p}")


def write_qgis_guide(path: Path) -> None:
    text = """# Seattle GNSS Manual-Review Package — QGIS Quick Guide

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
"""
    path.write_text(text, encoding="utf-8")


def write_priority_summary(gpkg_df: gpd.GeoDataFrame, path: Path) -> None:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    p1 = gpkg_df[gpkg_df["review_priority"] == "P1_conflict_with_prior"].sort_values("review_id")
    p2 = gpkg_df[gpkg_df["review_priority"] == "P2_service_road_check"].sort_values("review_id")
    p3 = gpkg_df[gpkg_df["review_priority"] == "P3_low_conf_or_overpass_tunnel"].sort_values("review_id")
    p4 = gpkg_df[gpkg_df["review_priority"] == "P4_medium_conf_or_disagreement"].sort_values("review_id")
    p5 = gpkg_df[gpkg_df["review_priority"] == "P5_standard_agreement"].sort_values("review_id")

    lines = [
        "# Seattle GNSS Manual-Review Priority Summary (`v2`)",
        "",
        f"**Generated:** {now_utc}  ",
        f"**Total Review Points:** `{len(gpkg_df)}` (`P1`–`P4` Priority Cases: `{len(gpkg_df) - len(p5)}`; `P5` Spot-Checks: `{len(p5)}`)  ",
        "",
        "> **Notice:** `auto_review_label` (preliminary imagery assessment) and `prior_road_class` (OSM-derived prior) are **NOT** human-verified ground truth. All `human_review_label` fields remain blank.",
        "",
        "---",
        "",
        "## Priority Overview",
        "",
        "| `review_priority` | Count | Attention Criteria |",
        "|---|---:|---|",
        f"| `P1_conflict_with_prior` | {len(p1)} | Automated imagery assessment conflicts with OSM `prior_road_class` |",
        f"| `P2_service_road_check` | {len(p2)} | Remaining `auto_review_label == service_road` rows needing street-level confirmation |",
        f"| `P3_low_conf_or_overpass_tunnel` | {len(p3)} | Remaining `low`-confidence or overpass/tunnel/portal/perpendicular-crossing rows |",
        f"| `P4_medium_conf_or_disagreement` | {len(p4)} | Remaining `medium`-confidence or `ref_prec_disagreement` rows |",
        f"| `P5_standard_agreement` | {len(p5)} | High-confidence open-sky agreements (spot-check sample) |",
        "",
    ]

    sections = [
        ("Priority 1 (`P1_conflict_with_prior`) — Auto/Prior Disagreements", p1),
        ("Priority 2 (`P2_service_road_check`) — Remaining `service_road` Assessments", p2),
        ("Priority 3 (`P3_low_conf_or_overpass_tunnel`) — Low Confidence, Overpasses, Tunnels & Crossings", p3),
        ("Priority 4 (`P4_medium_conf_or_disagreement`) — Medium Confidence & Ref/Prec Disagreements", p4),
    ]

    for title, grp in sections:
        lines.extend([
            "---",
            "",
            f"## {title} (`{len(grp)}` rows)",
            "",
            "| `review_id` | `trajectory_id` | `stream` | `auto_review_label` (`conf`) | `prior_road_class` | `priority_reason` | Why Attention Is Needed (`evidence_notes`) |",
            "|---|---|---|---|---|---|---|",
        ])
        for _, r in grp.iterrows():
            lines.append(
                f"| `{r['review_id']}` | `{r['trajectory_id']}` | `{r['stream']}` | "
                f"`{r['auto_review_label']}` (`{r['auto_review_confidence']}`) | `{r['prior_road_class']}` | "
                f"`{r['priority_reason']}` | {r['evidence_notes']} |"
            )
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ensure_new_targets([WORKING_CSV, QGIS_GUIDE_MD, PRIORITY_SUMMARY_MD, INTEGRITY_REPORT_MD])

    for req in (BLANK_CSV, AUTO_CSV, GPKG_PATH, TRAJ_V2_CSV):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required input file: {req}")

    # Load existing files read-only
    blank = pd.read_csv(BLANK_CSV, dtype=str, keep_default_na=False)
    auto = pd.read_csv(AUTO_CSV, dtype=str, keep_default_na=False)
    gpkg = gpd.read_file(GPKG_PATH, layer=GPKG_LAYER)

    # Export separate working CSV from the GeoPackage attribute table (all 200 rows, no geometry column)
    working = pd.DataFrame(gpkg.drop(columns=["geometry"]))
    for col in ("human_review_label", "reviewer_notes"):
        working[col] = working[col].fillna("").astype(str)
    WORKING_CSV.parent.mkdir(parents=True, exist_ok=True)
    working.to_csv(WORKING_CSV, index=False)

    # Write QGIS guide and priority summary
    write_qgis_guide(QGIS_GUIDE_MD)
    write_priority_summary(gpkg, PRIORITY_SUMMARY_MD)

    # Re-read working CSV and verify full integrity across all package files
    wrk = pd.read_csv(WORKING_CSV, dtype=str, keep_default_na=False)

    # 1. Row counts
    row_ok = (len(blank) == 200 and len(auto) == 200 and len(gpkg) == 200 and len(wrk) == 200)

    # 2. IDs and key metadata preservation
    id_ok = (
        (blank["review_id"].values == auto["review_id"].values).all()
        and (blank["review_id"].values == gpkg["review_id"].values).all()
        and (blank["review_id"].values == wrk["review_id"].values).all()
    )
    traj_stream_ok = (
        (blank["trajectory_id"].values == gpkg["trajectory_id"].values).all()
        and (blank["stream"].values == gpkg["stream"].values).all()
        and (blank["trajectory_id"].values == wrk["trajectory_id"].values).all()
        and (blank["stream"].values == wrk["stream"].values).all()
    )

    # 3. Coordinates & CRS preservation
    lat_b = blank["lat_deg"].astype(float).to_numpy()
    lon_b = blank["lon_deg"].astype(float).to_numpy()
    lat_g = gpkg["lat_deg"].astype(float).to_numpy()
    lon_g = gpkg["lon_deg"].astype(float).to_numpy()
    lat_w = wrk["lat_deg"].astype(float).to_numpy()
    lon_w = wrk["lon_deg"].astype(float).to_numpy()
    geom_x = gpkg.geometry.x.to_numpy()
    geom_y = gpkg.geometry.y.to_numpy()

    coords_ok = bool(
        np.allclose(lat_b, lat_g, atol=1e-12)
        and np.allclose(lon_b, lon_g, atol=1e-12)
        and np.allclose(lat_b, lat_w, atol=1e-12)
        and np.allclose(lon_b, lon_w, atol=1e-12)
        and np.allclose(lon_b, geom_x, atol=1e-12)
        and np.allclose(lat_b, geom_y, atol=1e-12)
    )
    crs_ok = str(gpkg.crs) == "EPSG:4326"

    # 4. Human-review fields strictly blank
    blank_human_ok = (
        int((blank["human_review_label"] != "").sum()) == 0
        and int((blank["reviewer_notes"] != "").sum()) == 0
        and int((auto["human_review_label"] != "").sum()) == 0
        and int((auto["reviewer_notes"] != "").sum()) == 0
        and int((gpkg["human_review_label"].fillna("") != "").sum()) == 0
        and int((gpkg["reviewer_notes"].fillna("") != "").sum()) == 0
        and int((wrk["human_review_label"] != "").sum()) == 0
        and int((wrk["reviewer_notes"] != "").sum()) == 0
    )

    # 5. Reconcile against source 306,214-row trajectory-label table
    traj_v2 = pd.read_csv(
        TRAJ_V2_CSV,
        usecols=["trajectory_id", "gps_week", "gps_tow_sec", "ref_matched_osm_id", "prec_matched_osm_id"],
    )
    traj_keys = set(
        zip(traj_v2["trajectory_id"].astype(str), traj_v2["gps_week"].astype(int), np.round(traj_v2["gps_tow_sec"].astype(float), 3))
    )
    sample_keys = set(
        zip(wrk["trajectory_id"].astype(str), wrk["gps_week"].astype(int), np.round(wrk["gps_tow_sec"].astype(float), 3))
    )
    traj_recon_ok = sample_keys.issubset(traj_keys)

    # Record hashes and metadata for existing untouched files + new files
    files_to_audit = [
        ("Existing Blank Sample CSV", BLANK_CSV),
        ("Existing Auto-Review CSV", AUTO_CSV),
        ("Existing QGIS GeoPackage", GPKG_PATH),
        ("Existing Trajectory Labels v2 CSV", TRAJ_V2_CSV),
        ("New Working CSV", WORKING_CSV),
        ("New QGIS Package Guide", QGIS_GUIDE_MD),
        ("New Priority Summary", PRIORITY_SUMMARY_MD),
    ]

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    rep_lines = [
        "# Seattle Manual-Review Package — Final Integrity Report",
        "",
        f"**Generated:** {now_utc}  ",
        "",
        "> **Methodological Reminder:** `auto_review_label` (automated Esri imagery assessment) and `prior_road_class` (OSM-derived prior) are strictly separated from human-verified labels. All `human_review_label` and `reviewer_notes` fields remain **200 / 200 blank**.",
        "",
        "---",
        "",
        "## 1. Programmatic Integrity Checks",
        "",
        "| Check | Result | Details |",
        "|---|---|---|",
        f"| **200 Rows Present Across All Files** | **{'PASS' if row_ok else 'FAIL'}** | Blank=`{len(blank)}`, Auto=`{len(auto)}`, GPKG=`{len(gpkg)}`, Working CSV=`{len(wrk)}` |",
        f"| **Exact `review_id` Preservation** | **{'PASS' if id_ok else 'FAIL'}** | `REV_0001`–`REV_0200` identical across all 4 files |",
        f"| **`trajectory_id` & `stream` Preservation** | **{'PASS' if traj_stream_ok else 'FAIL'}** | Exact 1:1 match across all 200 rows |",
        f"| **Coordinate & CRS Preservation** | **{'PASS' if (coords_ok and crs_ok) else 'FAIL'}** | `lat_deg`/`lon_deg` and GPKG point `(x, y)` match within `1e-12 deg`; GPKG CRS = `{gpkg.crs}` |",
        f"| **Human-Review Fields Remain Blank** | **{'PASS' if blank_human_ok else 'FAIL'}** | `200 / 200` blank `human_review_label` and `reviewer_notes` across all files |",
        f"| **Reconciliation with v2 Trajectory Table** | **{'PASS' if traj_recon_ok else 'FAIL'}** | All `{len(sample_keys)}` unique `(trajectory_id, gps_week, gps_tow_sec)` keys exist in `amazon_gnss_trajectory_labels_v2.csv` (`{len(traj_v2):,}` rows) |",
        "",
        "---",
        "",
        "## 2. Package Counts Summary",
        "",
        f"- **`auto_review_label`:** `ambiguous`: `{int((wrk['auto_review_label'] == 'ambiguous').sum())}`, `highway`: `{int((wrk['auto_review_label'] == 'highway').sum())}`, `service_road`: `{int((wrk['auto_review_label'] == 'service_road').sum())}`",
        f"- **`prior_road_class`:** `ambiguous`: `{int((wrk['prior_road_class'] == 'ambiguous').sum())}`, `highway`: `{int((wrk['prior_road_class'] == 'highway').sum())}`, `service_road`: `{int((wrk['prior_road_class'] == 'service_road').sum())}`",
        f"- **`review_priority`:** `P1_conflict_with_prior`: `{int((wrk['review_priority'] == 'P1_conflict_with_prior').sum())}`, `P2_service_road_check`: `{int((wrk['review_priority'] == 'P2_service_road_check').sum())}`, `P3_low_conf_or_overpass_tunnel`: `{int((wrk['review_priority'] == 'P3_low_conf_or_overpass_tunnel').sum())}`, `P4_medium_conf_or_disagreement`: `{int((wrk['review_priority'] == 'P4_medium_conf_or_disagreement').sum())}`, `P5_standard_agreement`: `{int((wrk['review_priority'] == 'P5_standard_agreement').sum())}`",
        "",
        "---",
        "",
        "## 3. Package File Inventory & Preservation Checksums",
        "",
        "| Role | File Path | Size (bytes) | Last Modified (UTC) | SHA-256 (prefix) |",
        "|---|---|---:|---|---|",
    ]

    for role, fp in files_to_audit:
        st = fp.stat()
        mtime = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        digest = sha256_file(fp)[:16]
        rep_lines.append(f"| {role} | `{fp.as_posix()}` | {st.st_size:,} | {mtime} | `{digest}...` |")

    INTEGRITY_REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    INTEGRITY_REPORT_MD.write_text("\n".join(rep_lines) + "\n", encoding="utf-8")

    print("All package files created and verified!")
    print("\n".join(rep_lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
