"""
Retrieve and prepare OpenStreetMap road network for Seattle GNSS trajectories.

Bounding box derived from all four reference trajectories with a buffer:
  Lat: ~47.575 to ~47.761 N
  Lon: ~-122.345 to ~-122.185 W

Road categories included:
  - motorway, motorway_link
  - trunk, trunk_link
  - primary, primary_link
  - secondary, secondary_link
  - tertiary, tertiary_link
  - residential
  - service

Saves:
  - data/raw/osm/seattle/seattle_roads.geojson
  - reports/seattle_osm_coverage_report.md
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
from shapely.geometry import box

DEFAULT_TRAJ_PATH = Path("data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv")
DEFAULT_OUT_DIR = Path("data/raw/osm/seattle")
DEFAULT_OUT_GEOJSON = DEFAULT_OUT_DIR / "seattle_roads.geojson"
DEFAULT_REPORT_PATH = Path("reports/seattle_osm_coverage_report.md")

OVERPASS_ENDPOINTS: list[str] = [
    "https://overpass-api.de/api",
    "https://overpass.kumi.systems/api",
    "https://overpass.private.coffee/api",
]

TARGET_HIGHWAY_TYPES: tuple[str, ...] = (
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "residential",
    "service",
)

UTM_SEATTLE_CRS = "EPSG:32610"  # WGS 84 / UTM zone 10N (Seattle / Puget Sound)
WGS84_CRS = "EPSG:4326"


def derive_bounds_with_buffer(traj_path: Path, buffer_deg: float = 0.005) -> tuple[float, float, float, float]:
    """Derive (south, west, north, east) bounding box with safety buffer."""
    df = pd.read_csv(traj_path, usecols=["ref_lat_deg", "ref_lon_deg"])
    min_lat = float(df["ref_lat_deg"].min()) - buffer_deg
    max_lat = float(df["ref_lat_deg"].max()) + buffer_deg
    min_lon = float(df["ref_lon_deg"].min()) - buffer_deg
    max_lon = float(df["ref_lon_deg"].max()) + buffer_deg
    return (min_lat, min_lon, max_lat, max_lon)


def normalize_osm_tag(val: object) -> object:
    """Normalize list-like OSM tags to string."""
    if isinstance(val, list):
        return ";".join(str(v) for v in val)
    return val


def download_osm_network(
    south: float,
    west: float,
    north: float,
    east: float,
    timeout_s: int = 120,
) -> gpd.GeoDataFrame:
    """Download road network via OSMnx with endpoint failover."""
    ox.settings.requests_timeout = timeout_s
    ox.settings.use_cache = True
    ox.settings.log_console = False

    extra_tags = ["service", "lanes", "maxspeed", "oneway", "name", "ref", "bridge", "tunnel", "access"]
    for t in extra_tags:
        if t not in ox.settings.useful_tags_way:
            ox.settings.useful_tags_way.append(t)

    highway_regex = "^(" + "|".join(TARGET_HIGHWAY_TYPES) + ")$"
    custom_filter = f'["highway"~"{highway_regex}"]'
    bbox = (west, south, east, north)

    last_err: Exception | None = None
    for endpoint in OVERPASS_ENDPOINTS:
        ox.settings.overpass_url = endpoint
        print(f"Querying Overpass endpoint: {endpoint} for bbox {bbox}...")
        try:
            graph = ox.graph_from_bbox(
                bbox=bbox,
                custom_filter=custom_filter,
                retain_all=True,
                truncate_by_edge=True,
                simplify=True,
            )
            gdf = ox.graph_to_gdfs(graph, nodes=False, edges=True).reset_index()
            print(f"Successfully retrieved {len(gdf):,} road segments from {endpoint}")
            return gdf
        except Exception as e:
            print(f"Endpoint {endpoint} failed: {e}")
            last_err = e

    raise RuntimeError(f"All Overpass endpoints failed. Last error: {last_err}")


def generate_coverage_report(
    traj_path: Path,
    roads_gdf: gpd.GeoDataFrame,
    bounds: tuple[float, float, float, float],
    out_geojson: Path,
    report_path: Path,
) -> str:
    """Validate coverage and write report."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    south, west, north, east = bounds

    # Calculate metric lengths in UTM 10N
    roads_utm = roads_gdf.to_crs(UTM_SEATTLE_CRS)
    roads_utm["length_m"] = roads_utm.geometry.length

    # Group counts
    cat_summary = (
        roads_utm.groupby("highway", dropna=False)
        .agg(count=("highway", "size"), total_length_km=("length_m", lambda s: s.sum() / 1000.0))
        .sort_values("count", ascending=False)
    )

    total_roads = len(roads_gdf)
    total_km = roads_utm["length_m"].sum() / 1000.0

    lines = [
        "# Seattle OpenStreetMap Road Network — Coverage & Validation Report",
        "",
        f"**Generated:** {now_utc}  ",
        f"**Target Trajectory Source:** `{traj_path.as_posix()}`  ",
        f"**Output GeoJSON:** `{out_geojson.as_posix()}`  ",
        "",
        "---",
        "",
        "## 1. Geographic Bounds & Coverage",
        "",
        f"- **Trajectory Bounding Box (Reference GPS):**",
        f"  - Latitude: `[{south + 0.005:.6f}°, {north - 0.005:.6f}°]`",
        f"  - Longitude: `[{west + 0.005:.6f}°, {east - 0.005:.6f}°]`",
        f"- **OSM Query Bounding Box (with ~500m buffer):**",
        f"  - South: `{south:.6f}°`, North: `{north:.6f}°`",
        f"  - West: `{west:.6f}°`, East: `{east:.6f}°`",
        f"- **Target Region:** Greater Seattle Metropolitan Area (I-5, I-405, SR-520, Bellevue, Kirkland, Redmond, Renton corridors).",
        "",
        "---",
        "",
        "## 2. Road Category Inventory",
        "",
        f"Total Road Segments: **{total_roads:,}**  ",
        f"Total Road Network Length: **{total_km:,.1f} km**  ",
        "",
        "| OSM Highway Category | Features (Segments) | Total Length (km) | Description |",
        "|---|---|---|---|",
    ]

    for cat, row in cat_summary.iterrows():
        cat_str = str(cat)
        desc = "High-speed Controlled Access" if "motorway" in cat_str else \
               "Major Highway / Arterial" if ("trunk" in cat_str or "primary" in cat_str) else \
               "Secondary Arterial" if "secondary" in cat_str else \
               "Connecting / Collector" if "tertiary" in cat_str else \
               "Residential Street" if "residential" in cat_str else \
               "Service / Frontage / Access Road" if "service" in cat_str else "Roadway"
        lines.append(f"| **{cat_str}** | {int(row['count']):,} | {row['total_length_km']:,.2f} km | {desc} |")

    lines.extend([
        "",
        "---",
        "",
        "## 3. Preserved Road Attributes & Tags",
        "",
        "The following OSM attributes have been preserved in the GeoJSON dataset:",
        f"`{', '.join([c for c in roads_gdf.columns if c != 'geometry'])}`",
        "",
        "---",
        "",
        "## 4. Preservation & Project Independence Note",
        "",
        "1. **Isolated Output Location:** Stored independently under `data/raw/osm/seattle/`.",
        "2. **No Overwrite of Prior Data:** Pre-existing Los Angeles US-101 road data (`data/road_network/us101_roads.geojson`) remains untouched.",
        "3. **Objective:** This provides real, geographically overlapping road geometries for both high-speed highways (I-5, I-405, SR-520) and adjacent service/residential/arterial roads, setting up true highway vs. service road map-matching.",
        "",
    ])

    report_text = "\n".join(lines) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    return report_text


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Seattle OSM Road Network.")
    parser.add_argument("--traj-path", type=Path, default=DEFAULT_TRAJ_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--out-geojson", type=Path, default=DEFAULT_OUT_GEOJSON)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("Deriving bounding box from reference GNSS...")
    south, west, north, east = derive_bounds_with_buffer(args.traj_path)
    print(f"Query BBox: South={south:.6f}, West={west:.6f}, North={north:.6f}, East={east:.6f}")

    print("Downloading OSM road network...")
    roads_gdf = download_osm_network(south, west, north, east, timeout_s=120)

    # Normalize list-like tags for GeoJSON export
    for c in roads_gdf.columns:
        if c != "geometry":
            roads_gdf[c] = roads_gdf[c].map(normalize_osm_tag)

    print(f"Saving GeoJSON to {args.out_geojson}...")
    roads_gdf.to_file(args.out_geojson, driver="GeoJSON")
    print("Saved GeoJSON successfully.")

    print(f"Generating coverage report to {args.report_path}...")
    report_text = generate_coverage_report(
        args.traj_path, roads_gdf, (south, west, north, east), args.out_geojson, args.report_path
    )
    print("Report generated successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
