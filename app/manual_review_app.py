"""
Local Browser-Based Manual Road Verification Tool (Seattle GNSS Project).

Official Project Title:
    DEVELOPING MAP-MATCHING: AI-ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD

Reads `data/labels/seattle/seattle_human_review_working_v1.csv` (strictly read-only)
and saves human review decisions exclusively to a separate output CSV
(`data/labels/seattle/seattle_human_review_decisions_v1.csv`), supporting safe
save-and-resume without modifying the original queue or source working CSV.

Uses only dependencies already installed in the project environment (`pandas`,
`geopandas`, `shapely`, Python stdlib `http.server`) with an interactive Leaflet
map (Esri World Imagery + OpenStreetMap basemaps, GNSS point, heading arrow,
EHPE circle, matched OSM road geometry, nearby OSM road context, and short
precision GNSS approach/exit track).

Never trains any model and never auto-fills or copies `prior_auto_review_label`
or `osm_prior_road_class` into `human_review_label`.

Usage:
    uv run python app/manual_review_app.py
"""

from __future__ import annotations

import argparse
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import html
import json
import math
from pathlib import Path
import sys
import threading
import urllib.parse
import webbrowser

import geopandas as gpd
import pandas as pd
from shapely import STRtree
from shapely.geometry import mapping

DEFAULT_SOURCE_CSV = Path("data/labels/seattle/seattle_human_review_working_v1.csv")
DEFAULT_QUEUE_CSV = Path("data/labels/seattle/seattle_human_review_queue_v1.csv")
DEFAULT_OUTPUT_CSV = Path("data/labels/seattle/seattle_human_review_decisions_v1.csv")
DEFAULT_ROADS_GEOJSON = Path("data/labels/seattle/seattle_roads_labeled_v2.geojson")
DEFAULT_TRAJ_CSV = Path("data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv")

UTM_CRS = "EPSG:32610"
WGS84_CRS = "EPSG:4326"
CONTEXT_RADIUS_M = 120.0
ALLOWED_HUMAN_LABELS = ("highway", "service_road", "ambiguous", "excluded")
WATCHLIST_IDS = frozenset({"HRQ_0011", "HRQ_0016", "HRQ_0017", "HRQ_0018"})

PRIORITY_RANK = {
    "P1_service_road_candidate": 1,
    "P2_offstreet_service_or_auto_service_check": 2,
    "P3_ramp_connector_or_disagreement": 3,
    "P4_highway_mainline_or_surface_baseline": 4,
}


def validate_review_dataframe(df: pd.DataFrame, expected_columns: list[str]) -> None:
    """Validate uniqueness, column preservation, and label integrity before saving or serving."""
    if list(df.columns) != expected_columns:
        raise ValueError("Review table columns do not match expected source schema.")
    if df["queue_id"].duplicated().any():
        dups = df.loc[df["queue_id"].duplicated(keep=False), "queue_id"].tolist()
        raise ValueError(f"Duplicate queue_id values detected: {dups[:5]}")
    if (df["queue_id"].str.strip() == "").any():
        raise ValueError("Blank queue_id detected in review table.")
    if df["matched_osm_id"].duplicated().any():
        dups = df.loc[df["matched_osm_id"].duplicated(keep=False), "matched_osm_id"].tolist()
        raise ValueError(f"Duplicate matched_osm_id values detected: {dups[:5]}")

    bad_labels = set(df["human_review_label"].unique()) - {"", *ALLOWED_HUMAN_LABELS}
    if bad_labels:
        raise ValueError(f"Invalid human_review_label value(s) detected: {sorted(bad_labels)}")

    # Keep review_status aligned cleanly with human_review_label
    blank_label = df["human_review_label"] == ""
    if (df.loc[blank_label, "review_status"] != "needs_review").any():
        raise ValueError("Unreviewed rows with blank human_review_label must have review_status='needs_review'.")
    if (df.loc[~blank_label, "review_status"] != "reviewed").any():
        raise ValueError("Labeled rows must have review_status='reviewed'.")


def sort_review_queue(df: pd.DataFrame) -> pd.DataFrame:
    """Order rows with the 26 P1 service-road candidates first, then P2, P3, P4."""
    out = df.copy()
    out["_prio_rank"] = out["review_priority_tier"].map(lambda v: PRIORITY_RANK.get(str(v), 99))
    out = out.sort_values(by=["_prio_rank", "queue_id"], kind="mergesort").drop(columns=["_prio_rank"])
    return out.reset_index(drop=True)


class ReviewStore:
    """Thread-safe state manager holding queue decisions, OSM context index, and trajectory traces."""

    def __init__(
        self,
        source_csv: Path,
        output_csv: Path,
        roads_geojson: Path,
        traj_csv: Path,
    ) -> None:
        if not source_csv.is_file():
            raise FileNotFoundError(f"Source working CSV not found: {source_csv}")
        if not roads_geojson.is_file():
            raise FileNotFoundError(f"Roads GeoJSON not found: {roads_geojson}")

        # Prevent overwriting protected source or original queue files
        resolved_out = output_csv.resolve()
        for protected in (source_csv.resolve(), DEFAULT_QUEUE_CSV.resolve()):
            if resolved_out == protected:
                raise ValueError(f"Refusing to use protected source CSV as output path: {output_csv}")

        self.source_csv = source_csv
        self.output_csv = output_csv
        self.lock = threading.Lock()

        src_df = pd.read_csv(source_csv, dtype=str, keep_default_na=False)
        self.expected_columns = list(src_df.columns)
        src_df = sort_review_queue(src_df)
        validate_review_dataframe(src_df, self.expected_columns)

        if output_csv.is_file():
            out_df = pd.read_csv(output_csv, dtype=str, keep_default_na=False)
            out_df = sort_review_queue(out_df)
            validate_review_dataframe(out_df, self.expected_columns)
            if set(out_df["queue_id"]) != set(src_df["queue_id"]):
                raise ValueError(
                    f"Existing output CSV {output_csv} queue_id set does not match {source_csv}."
                )
            self.df = out_df
            self.resumed_from_existing = True
        else:
            self.df = src_df.copy()
            output_csv.parent.mkdir(parents=True, exist_ok=True)
            self.df.to_csv(output_csv, index=False)
            self.resumed_from_existing = False

        # Index Seattle OSM road network in UTM + WGS84 for fast per-candidate spatial context
        roads_wgs = gpd.read_file(roads_geojson)[
            ["osm_id", "name", "highway", "road_class", "osm_service_subtype", "geometry"]
        ].copy()
        roads_wgs["osm_id_str"] = roads_wgs["osm_id"].astype(str)
        roads_utm = roads_wgs.to_crs(UTM_CRS)
        self.roads_wgs = roads_wgs
        self.roads_utm = roads_utm
        self.roads_tree = STRtree(roads_utm.geometry.values)
        self.roads_by_id = roads_wgs.set_index("osm_id_str")

        # Load lightweight 1 Hz trace coordinates (optional local context)
        self.traj_df: pd.DataFrame | None = None
        if traj_csv.is_file():
            tdf = pd.read_csv(
                traj_csv,
                usecols=["trajectory_id", "gps_week", "gps_tow_sec", "prec_lat_deg", "prec_lon_deg"],
                low_memory=False,
            )
            # Sample ~1 Hz steps (10-row stride within file) for fast trace rendering
            self.traj_df = tdf.iloc[::10].copy().reset_index(drop=True)

    def get_summary_list(self) -> dict:
        """Return candidate summaries and live review progress counts."""
        with self.lock:
            df = self.df
            total = len(df)
            reviewed = int((df["review_status"] == "reviewed").sum())
            p1_total = int((df["review_priority_tier"] == "P1_service_road_candidate").sum())
            p1_reviewed = int(
                ((df["review_priority_tier"] == "P1_service_road_candidate") & (df["review_status"] == "reviewed")).sum()
            )
            label_counts = df["human_review_label"].value_counts().to_dict()
            rows = []
            for _, r in df.iterrows():
                rows.append(
                    {
                        "queue_id": r["queue_id"],
                        "matched_osm_id": r["matched_osm_id"],
                        "review_priority_tier": r["review_priority_tier"],
                        "review_status": r["review_status"],
                        "human_review_label": r["human_review_label"],
                        "osm_highway": r["osm_highway"],
                        "osm_name": r["osm_name"],
                        "osm_prior_road_class": r["osm_prior_road_class"],
                        "prior_auto_review_label": r["prior_auto_review_label"],
                        "corridor_zone_id": r["corridor_zone_id"],
                        "prec_sog_mps": r["prec_sog_mps"],
                        "is_watchlist": r["queue_id"] in WATCHLIST_IDS,
                    }
                )
            return {
                "output_csv": self.output_csv.as_posix(),
                "source_csv": self.source_csv.as_posix(),
                "resumed_from_existing": self.resumed_from_existing,
                "total": total,
                "reviewed": reviewed,
                "unreviewed": total - reviewed,
                "p1_total": p1_total,
                "p1_reviewed": p1_reviewed,
                "human_label_counts": {lbl: int(label_counts.get(lbl, 0)) for lbl in ALLOWED_HUMAN_LABELS},
                "rows": rows,
            }

    def get_candidate_detail(self, queue_id: str) -> dict:
        """Return candidate attributes, matched road geometry, nearby context roads, and trace snippet."""
        with self.lock:
            matches = self.df[self.df["queue_id"] == queue_id]
            if matches.empty:
                raise KeyError(f"Unknown queue_id: {queue_id}")
            rec = matches.iloc[0].to_dict()

        oid = str(rec["matched_osm_id"])
        lat = float(rec["prec_lat_deg"])
        lon = float(rec["prec_lon_deg"])

        # Matched road geometry + nearby context geometries from GeoJSON
        matched_feature = None
        nearby_features = []

        pt_utm = gpd.GeoSeries.from_xy([lon], [lat], crs=WGS84_CRS).to_crs(UTM_CRS).iloc[0]
        if oid in self.roads_by_id.index:
            m_row = self.roads_by_id.loc[oid]
            if isinstance(m_row, pd.DataFrame):
                m_row = m_row.iloc[0]
            matched_feature = {
                "type": "Feature",
                "geometry": mapping(m_row.geometry),
                "properties": {
                    "osm_id": oid,
                    "name": "" if pd.isna(m_row["name"]) else str(m_row["name"]),
                    "highway": "" if pd.isna(m_row["highway"]) else str(m_row["highway"]),
                    "osm_service_subtype": "" if pd.isna(m_row["osm_service_subtype"]) else str(m_row["osm_service_subtype"]),
                    "osm_prior_road_class": "" if pd.isna(m_row["road_class"]) else str(m_row["road_class"]),
                },
            }
            search_geom = self.roads_utm.loc[self.roads_utm["osm_id_str"] == oid, "geometry"].iloc[0].buffer(CONTEXT_RADIUS_M)
        else:
            search_geom = pt_utm.buffer(CONTEXT_RADIUS_M)

        for idx in self.roads_tree.query(search_geom):
            row_w = self.roads_wgs.iloc[idx]
            other_id = str(row_w["osm_id_str"])
            if other_id == oid:
                continue
            dist_m = float(pt_utm.distance(self.roads_utm.iloc[idx].geometry))
            if dist_m > CONTEXT_RADIUS_M + 40.0 and not self.roads_utm.iloc[idx].geometry.intersects(search_geom):
                continue
            nearby_features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(row_w.geometry),
                    "properties": {
                        "osm_id": other_id,
                        "name": "" if pd.isna(row_w["name"]) else str(row_w["name"]),
                        "highway": "" if pd.isna(row_w["highway"]) else str(row_w["highway"]),
                        "osm_service_subtype": "" if pd.isna(row_w["osm_service_subtype"]) else str(row_w["osm_service_subtype"]),
                        "osm_prior_road_class": "" if pd.isna(row_w["road_class"]) else str(row_w["road_class"]),
                        "dist_from_pt_m": round(dist_m, 1),
                    },
                }
            )

        # Short precision trajectory window (+- 15 seconds) for approach/exit visual cues
        trace_coords = []
        if self.traj_df is not None:
            tid = rec["trajectory_id"]
            week = int(rec["gps_week"])
            tow = float(rec["gps_tow_sec"])
            sub = self.traj_df[
                (self.traj_df["trajectory_id"] == tid)
                & (self.traj_df["gps_week"] == week)
                & (self.traj_df["gps_tow_sec"] >= tow - 15.0)
                & (self.traj_df["gps_tow_sec"] <= tow + 15.0)
            ]
            trace_coords = [[float(r.prec_lat_deg), float(r.prec_lon_deg)] for r in sub.itertuples()]

        return {
            "record": rec,
            "is_watchlist": queue_id in WATCHLIST_IDS,
            "matched_geojson": {"type": "FeatureCollection", "features": [matched_feature] if matched_feature else []},
            "nearby_geojson": {"type": "FeatureCollection", "features": nearby_features},
            "trace_coords": trace_coords,
        }

    def save_decision(
        self,
        queue_id: str,
        human_review_label: str,
        verification_source: str,
        reviewer_notes: str,
    ) -> dict:
        """Validate and persist a single human decision to the separate output CSV."""
        lbl = human_review_label.strip()
        src = verification_source.strip()
        notes = reviewer_notes.strip()

        if lbl != "" and lbl not in ALLOWED_HUMAN_LABELS:
            raise ValueError(f"Invalid human_review_label '{lbl}'. Must be blank or one of {ALLOWED_HUMAN_LABELS}.")

        new_status = "reviewed" if lbl in ALLOWED_HUMAN_LABELS else "needs_review"

        with self.lock:
            mask = self.df["queue_id"] == queue_id
            if not mask.any():
                raise KeyError(f"Unknown queue_id: {queue_id}")

            updated = self.df.copy()
            updated.loc[mask, "human_review_label"] = lbl
            updated.loc[mask, "verification_source"] = src
            updated.loc[mask, "reviewer_notes"] = notes
            updated.loc[mask, "review_status"] = new_status
            validate_review_dataframe(updated, self.expected_columns)

            tmp_path = self.output_csv.with_suffix(".csv.tmp")
            updated.to_csv(tmp_path, index=False)
            tmp_path.replace(self.output_csv)
            self.df = updated

        return {
            "ok": True,
            "queue_id": queue_id,
            "human_review_label": lbl,
            "review_status": new_status,
            "summary": self.get_summary_list(),
        }


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Seattle GNSS Manual Road Review Tool</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  :root {
    --bg: #f6f8fb; --card: #ffffff; --border: #dce2ec; --text: #1b2430;
    --muted: #5a6678; --accent: #1d4ed8; --warn-bg: #fff7ed; --warn-border: #fb923c;
    --prior-bg: #f1f5f9; --ok: #15803d;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header {
    background: #0f172a; color: #f8fafc; padding: 10px 18px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
  }
  header h1 { margin: 0; font-size: 16px; font-weight: 700; }
  header .sub { font-size: 12px; color: #cbd5e1; }
  .pill { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #1e293b; color: #e2e8f0; }
  .pill.p1 { background: #1d4ed8; color: #fff; }
  .pill.warn { background: #c2410c; color: #fff; }
  .layout { display: grid; grid-template-columns: 310px 1fr 390px; height: calc(100vh - 58px); min-height: 600px; }
  .sidebar { background: var(--card); border-right: 1px solid var(--border); display: flex; flex-direction: column; overflow: hidden; }
  .filters { padding: 10px; border-bottom: 1px solid var(--border); display: grid; gap: 6px; background: #f8fafc; }
  .filters select, .filters input { width: 100%; padding: 6px 8px; border: 1px solid var(--border); border-radius: 6px; font-size: 12px; }
  .queue-list { overflow-y: auto; flex: 1; }
  .q-item {
    padding: 8px 10px; border-bottom: 1px solid #eef2f7; cursor: pointer; font-size: 12px;
    display: flex; justify-content: space-between; align-items: center; gap: 6px;
  }
  .q-item:hover { background: #f1f5f9; }
  .q-item.active { background: #dbeafe; border-left: 4px solid var(--accent); }
  .badge { font-size: 11px; padding: 2px 6px; border-radius: 4px; font-weight: 600; white-space: nowrap; }
  .b-needs { background: #e2e8f0; color: #334155; }
  .b-hw { background: #dcfce7; color: #166534; }
  .b-sr { background: #dbeafe; color: #1e40af; }
  .b-amb { background: #fef9c3; color: #854d0e; }
  .b-exc { background: #fee2e2; color: #991b1b; }
  .center-pane { display: flex; flex-direction: column; padding: 10px; gap: 10px; overflow: hidden; }
  #map { flex: 1; min-height: 360px; border-radius: 8px; border: 1px solid var(--border); background: #e2e8f0; }
  .map-legend { font-size: 12px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 14px; align-items: center; background: var(--card); padding: 7px 10px; border: 1px solid var(--border); border-radius: 6px; }
  .swatch { display: inline-block; width: 12px; height: 4px; vertical-align: middle; margin-right: 4px; }
  .right-pane { background: var(--card); border-left: 1px solid var(--border); padding: 12px 14px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; }
  .card { border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; background: #fff; }
  .card.prior { background: var(--prior-bg); border-style: dashed; }
  .card.watchlist { background: var(--warn-bg); border: 2px solid var(--warn-border); }
  .card h2 { margin: 0 0 8px 0; font-size: 13px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
  .kv { display: grid; grid-template-columns: 132px 1fr; gap: 4px 8px; font-size: 12.5px; }
  .kv .k { color: var(--muted); font-weight: 600; }
  .kv .v { word-break: break-word; }
  .nav-bar { display: flex; gap: 6px; flex-wrap: wrap; }
  button {
    padding: 7px 11px; border-radius: 6px; border: 1px solid var(--border); background: #fff;
    cursor: pointer; font-size: 12.5px; font-weight: 600;
  }
  button:hover { background: #f1f5f9; }
  button.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
  button.primary:hover { background: #1e40af; }
  button.danger { color: #991b1b; border-color: #fecaca; background: #fef2f2; }
  .label-grid { display: grid; gap: 6px; margin-bottom: 8px; }
  .radio-row {
    display: flex; align-items: flex-start; gap: 8px; padding: 7px 9px; border: 1px solid var(--border);
    border-radius: 6px; cursor: pointer; font-size: 12.5px;
  }
  .radio-row:hover { background: #f8fafc; }
  .radio-row input { margin-top: 2px; }
  .field-label { display: block; font-size: 12px; font-weight: 600; margin: 6px 0 3px; color: var(--text); }
  input[type=text], textarea { width: 100%; padding: 7px 8px; border: 1px solid var(--border); border-radius: 6px; font-size: 12.5px; font-family: inherit; }
  .presets { display: flex; flex-wrap: wrap; gap: 4px; margin: 4px 0 6px; }
  .presets button { font-size: 11px; padding: 3px 7px; font-weight: 500; }
  .links { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 6px; }
  .links a { font-size: 12px; color: var(--accent); font-weight: 600; text-decoration: none; border: 1px solid #bfdbfe; background: #eff6ff; padding: 4px 8px; border-radius: 5px; }
  .links a:hover { background: #dbeafe; }
  .status-msg { font-size: 12px; font-weight: 600; min-height: 18px; color: var(--ok); }
  @media (max-width: 1150px) { .layout { grid-template-columns: 260px 1fr 340px; } }
</style>
</head>
<body>
<header>
  <div>
    <h1>Seattle GNSS Manual Road-Labeling Workbench</h1>
    <div class="sub">DEVELOPING MAP-MATCHING: AI-ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD</div>
  </div>
  <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center;">
    <span class="pill p1" id="p1Progress">P1 Service Roads: 0 / 26</span>
    <span class="pill" id="overallProgress">Total Reviewed: 0 / 120</span>
    <span class="pill" id="outputPathPill">Output: ...</span>
  </div>
</header>

<div class="layout">
  <aside class="sidebar">
    <div class="filters">
      <select id="tierFilter">
        <option value="ALL">All Tiers (120 rows, P1 first)</option>
        <option value="P1_service_road_candidate" selected>P1: Service-Road Candidates First (26)</option>
        <option value="WATCHLIST">Special Watch-List: Green Lake / I-5 High Speed (4)</option>
        <option value="P2_offstreet_service_or_auto_service_check">P2: Off-Street Service / Auto Check (17)</option>
        <option value="P3_ramp_connector_or_disagreement">P3: Ramps / Connectors / Disagreements (29)</option>
        <option value="P4_highway_mainline_or_surface_baseline">P4: Highway Mainline / Surface Baseline (48)</option>
      </select>
      <select id="statusFilter">
        <option value="ALL">Status: All</option>
        <option value="needs_review">Unreviewed Only (blank)</option>
        <option value="reviewed">Reviewed Only</option>
      </select>
      <input id="searchBox" type="text" placeholder="Search HRQ_xxxx, OSM ID, or road name..." />
    </div>
    <div class="queue-list" id="queueList"></div>
  </aside>

  <main class="center-pane">
    <div class="nav-bar">
      <button id="prevBtn">&larr; Previous</button>
      <button id="nextBtn">Next &rarr;</button>
      <button id="nextUnrevBtn" class="primary">Jump to Next Unreviewed</button>
      <span id="currentHeader" style="font-weight:700; font-size:14px; align-self:center; margin-left:6px;"></span>
    </div>
    <div id="map"></div>
    <div class="map-legend">
      <span><span class="swatch" style="background:#ef4444; height:10px; width:10px; border-radius:50%;"></span>GNSS Precision Point + EHPE</span>
      <span><span class="swatch" style="background:#06b6d4; height:5px;"></span>Matched OSM Geometry</span>
      <span><span class="swatch" style="background:#f59e0b;"></span>Nearby Highway (Context)</span>
      <span><span class="swatch" style="background:#3b82f6;"></span>Nearby Service Road (Context)</span>
      <span><span class="swatch" style="background:#64748b;"></span>Other Nearby Roads</span>
      <span><span class="swatch" style="background:#a855f7; border-top:2px dashed #a855f7;"></span>GNSS +/-15s Trace</span>
    </div>
  </main>

  <section class="right-pane">
    <div id="watchlistBanner" class="card watchlist" style="display:none;">
      <h2 style="color:#9a3412;">Special Watch-List: Green Lake / I-5 High Speed</h2>
      <div style="font-size:12.5px; line-height:1.4;">
        This candidate shows freeway-level GNSS speed (~24-26 m/s / ~54-58 mph) southbound right next to I-5 while OSM matched a service way. Inspect aerial imagery and street context carefully to check if this is an I-5 express/bus facility (<b>highway</b>), an off-road Park &amp; Ride GPS mismatch (<b>excluded</b>), or unresolved (<b>ambiguous</b>).
      </div>
    </div>

    <div class="card">
      <h2>Human Verification Entry (Saved to Separate Output CSV)</h2>
      <div class="label-grid">
        <label class="radio-row"><input type="radio" name="hlabel" value="highway" /><div><b>highway</b> &mdash; Main highway carriageway or dedicated freeway ramp</div></label>
        <label class="radio-row"><input type="radio" name="hlabel" value="service_road" /><div><b>service_road</b> &mdash; Through-capable frontage road, local service road, or public alley alongside a main road</div></label>
        <label class="radio-row"><input type="radio" name="hlabel" value="ambiguous" /><div><b>ambiguous</b> &mdash; Unclear function, surface city street, parking aisle, driveway, tunnel lid, or canopy occlusion</div></label>
        <label class="radio-row"><input type="radio" name="hlabel" value="excluded" /><div><b>excluded</b> &mdash; Invalid/unsuitable candidate (e.g., high-speed freeway trajectory snapped onto side facility)</div></label>
      </div>
      <label class="field-label" for="verSource">Verification Source Used</label>
      <input id="verSource" type="text" placeholder="e.g., Esri World Imagery + Street View" />
      <div class="presets">
        <button type="button" onclick="setSource('Esri World Imagery')">+ Esri Imagery</button>
        <button type="button" onclick="setSource('Esri World Imagery + OSM Map Context')">+ Esri + OSM</button>
        <button type="button" onclick="setSource('Esri World Imagery + Street View')">+ Imagery + Street View</button>
      </div>
      <label class="field-label" for="revNotes">Reviewer Notes</label>
      <textarea id="revNotes" rows="2" placeholder="Record brief visual evidence, overpass/frontage observations, or mismatch reason..."></textarea>
      <div class="nav-bar" style="margin-top:8px;">
        <button id="saveBtn" class="primary">Save Decision</button>
        <button id="saveNextBtn" class="primary">Save &amp; Next Unreviewed</button>
        <button id="clearBtn" class="danger">Clear (Leave Blank)</button>
      </div>
      <div id="saveStatus" class="status-msg" style="margin-top:6px;"></div>
    </div>

    <div class="card">
      <h2>Candidate Telemetry &amp; OSM Tags</h2>
      <div class="kv" id="candidateMeta"></div>
      <div class="links" id="externalLinks"></div>
    </div>

    <div class="card prior">
      <h2>Unverified OSM Prior &amp; Auto-Review Reference (NOT Ground Truth)</h2>
      <div class="kv" id="priorMeta"></div>
    </div>
  </section>
</div>

<script>
let summary = null;
let filteredRows = [];
let currentId = null;
let map = null;
let layerGroup = null;

function esc(val) {
  return String(val ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function setSource(txt) {
  document.getElementById('verSource').value = txt;
}

function initMap() {
  map = L.map('map', { zoomControl: true }).setView([47.62, -122.30], 13);
  const esri = L.tileLayer(
    'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    { maxZoom: 20, attribution: 'Esri World Imagery' }
  );
  const osm = L.tileLayer(
    'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
    { maxZoom: 20, attribution: '&copy; OpenStreetMap contributors' }
  );
  esri.addTo(map);
  L.control.layers({ 'Esri Aerial Imagery': esri, 'OpenStreetMap': osm }).addTo(map);
  layerGroup = L.layerGroup().addTo(map);
}

function statusBadge(row) {
  if (!row.human_review_label) return '<span class="badge b-needs">needs_review</span>';
  const cls = { highway: 'b-hw', service_road: 'b-sr', ambiguous: 'b-amb', excluded: 'b-exc' }[row.human_review_label] || 'b-needs';
  return `<span class="badge ${cls}">${esc(row.human_review_label)}</span>`;
}

function applyFilters() {
  const tier = document.getElementById('tierFilter').value;
  const st = document.getElementById('statusFilter').value;
  const q = document.getElementById('searchBox').value.trim().toLowerCase();
  filteredRows = (summary.rows || []).filter(r => {
    if (tier === 'WATCHLIST' && !r.is_watchlist) return false;
    else if (tier !== 'ALL' && tier !== 'WATCHLIST' && r.review_priority_tier !== tier) return false;
    if (st !== 'ALL' && r.review_status !== st) return false;
    if (q) {
      const hay = `${r.queue_id} ${r.matched_osm_id} ${r.osm_name} ${r.corridor_zone_id}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
  renderQueueList();
}

function renderQueueList() {
  const el = document.getElementById('queueList');
  el.innerHTML = filteredRows.map(r => `
    <div class="q-item ${r.queue_id === currentId ? 'active' : ''}" onclick="selectCandidate('${esc(r.queue_id)}')">
      <div>
        <div><b>${esc(r.queue_id)}</b> ${r.is_watchlist ? '<span class="pill warn" style="padding:1px 5px;font-size:10px;">I-5 WATCH</span>' : ''}</div>
        <div style="color:#475569;">OSM ${esc(r.matched_osm_id)} &bull; ${esc(r.osm_highway)} ${r.osm_name ? '&bull; ' + esc(r.osm_name) : ''}</div>
        <div style="color:#64748b;font-size:11px;">${esc(r.prec_sog_mps)} m/s &bull; ${esc(r.corridor_zone_id)}</div>
      </div>
      ${statusBadge(r)}
    </div>
  `).join('') || '<div style="padding:14px;color:#64748b;font-size:12.5px;">No candidates match current filter.</div>';
}

function updateHeaderCounts() {
  document.getElementById('p1Progress').textContent = `P1 Service Roads: ${summary.p1_reviewed} / ${summary.p1_total}`;
  document.getElementById('overallProgress').textContent = `Total Reviewed: ${summary.reviewed} / ${summary.total}`;
  document.getElementById('outputPathPill').textContent = `Output: ${summary.output_csv}`;
}

function contextColor(priorCls) {
  if (priorCls === 'highway') return '#f59e0b';
  if (priorCls === 'service_road') return '#3b82f6';
  return '#64748b';
}

async function selectCandidate(queueId) {
  currentId = queueId;
  renderQueueList();
  document.getElementById('saveStatus').textContent = '';

  const resp = await fetch(`/api/candidate/${encodeURIComponent(queueId)}`);
  const data = await resp.json();
  const r = data.record;

  document.getElementById('currentHeader').textContent =
    `${r.queue_id} | OSM ${r.matched_osm_id} (${r.osm_highway || 'unknown'}) | ${r.review_status}`;
  document.getElementById('watchlistBanner').style.display = data.is_watchlist ? 'block' : 'none';

  // Form population (never copies prior_auto_review_label)
  document.querySelectorAll('input[name="hlabel"]').forEach(rb => {
    rb.checked = (rb.value === r.human_review_label);
  });
  document.getElementById('verSource').value = r.verification_source || '';
  document.getElementById('revNotes').value = r.reviewer_notes || '';

  const sog = parseFloat(r.prec_sog_mps || '0');
  const mph = (sog * 2.23694).toFixed(1);

  document.getElementById('candidateMeta').innerHTML = `
    <div class="k">HRQ / OSM ID</div><div class="v"><b>${esc(r.queue_id)}</b> / <b>${esc(r.matched_osm_id)}</b></div>
    <div class="k">Role &amp; Tags</div><div class="v">${esc(r.road_role_category)} (<code>highway=${esc(r.osm_highway)}</code>${r.osm_service_subtype ? `, <code>service=${esc(r.osm_service_subtype)}</code>` : ''})</div>
    <div class="k">OSM Name / Ref</div><div class="v">${esc(r.osm_name || '(unnamed)')}${r.osm_ref ? ` &bull; Ref: <b>${esc(r.osm_ref)}</b>` : ''}</div>
    <div class="k">Extra OSM Tags</div><div class="v">oneway=${esc(r.osm_oneway || '-')}, lanes=${esc(r.osm_lanes || '-')}, maxspeed=${esc(r.osm_maxspeed || '-')}, access=${esc(r.osm_access || '-')}, bridge=${esc(r.osm_bridge || '-')}, tunnel=${esc(r.osm_tunnel || '-')}</div>
    <div class="k">Corridor Zone</div><div class="v">${esc(r.corridor_context_label)}</div>
    <div class="k">GNSS Coords</div><div class="v">${esc(r.prec_lat_deg)}, ${esc(r.prec_lon_deg)}</div>
    <div class="k">Speed &amp; Heading</div><div class="v"><b>${esc(r.prec_sog_mps)} m/s</b> (~${mph} mph) &bull; COG ${esc(r.prec_cog_deg)}&deg;</div>
    <div class="k">GNSS &amp; Match QC</div><div class="v">EHPE=${esc(r.prec_ehpe_m)} m &bull; Snap=${esc(r.prec_snap_dist_m)} m &bull; Conf=${esc(r.prec_conf_score)} &bull; Ambig=${esc(r.prec_ambiguity_m)} m</div>
    <div class="k">Trajectory</div><div class="v">${esc(r.trajectory_id)} (all: ${esc(r.observed_trajectories)}; 1Hz=${esc(r.precision_anchor_count_1hz)})</div>
    <div class="k">Nearby (&lt;=75m)</div><div class="v">${esc(r.nearby_roads_within_75m || 'None listed')}</div>
  `;

  document.getElementById('externalLinks').innerHTML = `
    <a href="${esc(r.osm_way_url)}" target="_blank" rel="noopener">Open OSM Way (${esc(r.matched_osm_id)})</a>
    <a href="${esc(r.osm_map_url)}" target="_blank" rel="noopener">Open OSM Point Map</a>
  `;

  document.getElementById('priorMeta').innerHTML = `
    <div class="k">OSM Prior Class</div><div class="v">${esc(r.osm_prior_road_class)} (${esc(r.osm_prior_label_rule)})</div>
    <div class="k">Auto-Review</div><div class="v">${esc(r.prior_auto_review_label)} ${r.prior_auto_review_confidence ? `(${esc(r.prior_auto_review_confidence)})` : ''} &mdash; <i>${esc(r.prior_auto_review_status)}</i></div>
    <div class="k">Ref Disagreement</div><div class="v">${esc(r.flag_any_ref_prec_disagreement_on_road)} (ref epoch prior: ${esc(r.ref_prior_road_class_at_epoch)})</div>
  `;

  // Render Leaflet overlays
  layerGroup.clearLayers();
  const lat = parseFloat(r.prec_lat_deg);
  const lon = parseFloat(r.prec_lon_deg);
  const ehpe = Math.max(parseFloat(r.prec_ehpe_m || '1'), 1.0);
  const cogRad = (parseFloat(r.prec_cog_deg || '0') * Math.PI) / 180.0;

  if (data.nearby_geojson && data.nearby_geojson.features.length) {
    L.geoJSON(data.nearby_geojson, {
      style: f => ({ color: contextColor(f.properties.osm_prior_road_class), weight: 3, opacity: 0.7 }),
      onEachFeature: (f, lyr) => {
        const p = f.properties;
        lyr.bindPopup(`<b>Nearby OSM ${esc(p.osm_id)}</b><br/>Name: ${esc(p.name || '(unnamed)')}<br/>highway=${esc(p.highway)} ${esc(p.osm_service_subtype)}<br/>OSM prior (unverified): ${esc(p.osm_prior_road_class)}<br/>Dist: ${esc(p.dist_from_pt_m)} m`);
      }
    }).addTo(layerGroup);
  }

  if (data.matched_geojson && data.matched_geojson.features.length) {
    L.geoJSON(data.matched_geojson, {
      style: () => ({ color: '#06b6d4', weight: 6, opacity: 0.95 }),
      onEachFeature: (f, lyr) => {
        const p = f.properties;
        lyr.bindPopup(`<b>Matched OSM ${esc(p.osm_id)}</b><br/>Name: ${esc(p.name || '(unnamed)')}<br/>highway=${esc(p.highway)} ${esc(p.osm_service_subtype)}`);
      }
    }).addTo(layerGroup);
  }

  if (data.trace_coords && data.trace_coords.length > 1) {
    L.polyline(data.trace_coords, { color: '#a855f7', weight: 3, dashArray: '6 5', opacity: 0.9 }).addTo(layerGroup);
  }

  L.circle([lat, lon], { radius: ehpe, color: '#ef4444', weight: 1.5, fillOpacity: 0.15 }).addTo(layerGroup);
  // Short heading arrow (~25 m forward)
  const dLat = (25.0 * Math.cos(cogRad)) / 111320.0;
  const dLon = (25.0 * Math.sin(cogRad)) / (111320.0 * Math.cos((lat * Math.PI) / 180.0));
  L.polyline([[lat, lon], [lat + dLat, lon + dLon]], { color: '#dc2626', weight: 3 }).addTo(layerGroup);
  L.circleMarker([lat, lon], { radius: 7, color: '#7f1d1d', weight: 2, fillColor: '#ef4444', fillOpacity: 1.0 })
    .bindPopup(`<b>${esc(r.queue_id)}</b><br/>Speed: ${esc(r.prec_sog_mps)} m/s (${mph} mph)<br/>Heading: ${esc(r.prec_cog_deg)}&deg;<br/>EHPE: ${esc(r.prec_ehpe_m)} m`)
    .addTo(layerGroup);

  map.setView([lat, lon], 18);
}

async function saveCurrent(advanceAfter = false) {
  if (!currentId) return;
  const checked = document.querySelector('input[name="hlabel"]:checked');
  const lbl = checked ? checked.value : '';
  const src = document.getElementById('verSource').value;
  const notes = document.getElementById('revNotes').value;
  const statusEl = document.getElementById('saveStatus');

  const resp = await fetch('/api/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ queue_id: currentId, human_review_label: lbl, verification_source: src, reviewer_notes: notes }),
  });
  const res = await resp.json();
  if (!resp.ok) {
    statusEl.style.color = '#991b1b';
    statusEl.textContent = res.error || 'Error saving decision.';
    return;
  }
  summary = res.summary;
  updateHeaderCounts();
  applyFilters();
  statusEl.style.color = '#15803d';
  statusEl.textContent = lbl ? `Saved "${lbl}" for ${currentId}.` : `Cleared ${currentId} (needs_review).`;

  if (advanceAfter) {
    jumpNextUnreviewed();
  }
}

function jumpNextUnreviewed() {
  const idx = filteredRows.findIndex(r => r.queue_id === currentId);
  const nextRow = filteredRows.slice(idx + 1).find(r => r.review_status === 'needs_review')
    || filteredRows.find(r => r.review_status === 'needs_review')
    || (summary.rows || []).find(r => r.review_status === 'needs_review');
  if (nextRow) {
    if (!filteredRows.some(r => r.queue_id === nextRow.queue_id)) {
      document.getElementById('tierFilter').value = 'ALL';
      document.getElementById('statusFilter').value = 'ALL';
      applyFilters();
    }
    selectCandidate(nextRow.queue_id);
  }
}

async function bootstrap() {
  initMap();
  const resp = await fetch('/api/summary');
  summary = await resp.json();
  updateHeaderCounts();
  applyFilters();
  if (filteredRows.length > 0) {
    selectCandidate(filteredRows[0].queue_id);
  } else if (summary.rows.length > 0) {
    document.getElementById('tierFilter').value = 'ALL';
    applyFilters();
    selectCandidate(filteredRows[0].queue_id);
  }
}

document.getElementById('tierFilter').addEventListener('change', () => {
  applyFilters();
  if (filteredRows.length > 0 && !filteredRows.some(r => r.queue_id === currentId)) {
    selectCandidate(filteredRows[0].queue_id);
  }
});
document.getElementById('statusFilter').addEventListener('change', applyFilters);
document.getElementById('searchBox').addEventListener('input', applyFilters);
document.getElementById('prevBtn').addEventListener('click', () => {
  const idx = filteredRows.findIndex(r => r.queue_id === currentId);
  if (idx > 0) selectCandidate(filteredRows[idx - 1].queue_id);
});
document.getElementById('nextBtn').addEventListener('click', () => {
  const idx = filteredRows.findIndex(r => r.queue_id === currentId);
  if (idx >= 0 && idx + 1 < filteredRows.length) selectCandidate(filteredRows[idx + 1].queue_id);
});
document.getElementById('nextUnrevBtn').addEventListener('click', jumpNextUnreviewed);
document.getElementById('saveBtn').addEventListener('click', () => saveCurrent(false));
document.getElementById('saveNextBtn').addEventListener('click', () => saveCurrent(true));
document.getElementById('clearBtn').addEventListener('click', async () => {
  document.querySelectorAll('input[name="hlabel"]').forEach(rb => { rb.checked = false; });
  document.getElementById('verSource').value = '';
  document.getElementById('revNotes').value = '';
  await saveCurrent(false);
});

bootstrap();
</script>
</body>
</html>
"""


class ReviewHTTPHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the single-page UI and JSON API."""

    store: ReviewStore

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, content: str) -> None:
        body = content.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return  # Keep terminal clean unless errors occur

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self._send_html(INDEX_HTML)
            return
        if path == "/api/summary":
            self._send_json(self.store.get_summary_list())
            return
        if path.startswith("/api/candidate/"):
            qid = urllib.parse.unquote(path.removeprefix("/api/candidate/")).strip()
            try:
                self._send_json(self.store.get_candidate_detail(qid))
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            return

        self._send_json({"error": f"Unknown endpoint: {html.escape(path)}"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/save":
            self._send_json({"error": "Unknown POST endpoint"}, status=HTTPStatus.NOT_FOUND)
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
            result = self.store.save_decision(
                queue_id=str(payload.get("queue_id", "")),
                human_review_label=str(payload.get("human_review_label", "")),
                verification_source=str(payload.get("verification_source", "")),
                reviewer_notes=str(payload.get("reviewer_notes", "")),
            )
            self._send_json(result)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch local browser manual-review tool for Seattle GNSS.")
    parser.add_argument("--source-csv", type=Path, default=DEFAULT_SOURCE_CSV)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--roads-geojson", type=Path, default=DEFAULT_ROADS_GEOJSON)
    parser.add_argument("--traj-csv", type=Path, default=DEFAULT_TRAJ_CSV)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open web browser.")
    parser.add_argument(
        "--init-only",
        action="store_true",
        help="Validate schema and initialize separate output CSV if absent, then exit.",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    store = ReviewStore(
        source_csv=args.source_csv,
        output_csv=args.output_csv,
        roads_geojson=args.roads_geojson,
        traj_csv=args.traj_csv,
    )
    summary = store.get_summary_list()
    print(
        f"Loaded {summary['total']} unique candidates "
        f"(P1 service_road={summary['p1_total']}, reviewed={summary['reviewed']}) "
        f"-> saving separately to {args.output_csv}"
    )
    if args.init_only:
        return 0

    handler_cls = type("BoundReviewHandler", (ReviewHTTPHandler,), {"store": store})
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    url = f"http://{args.host}:{args.port}"
    print(f"Manual-review server listening at {url} (Press Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping manual-review server cleanly.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
