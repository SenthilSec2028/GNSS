"""
Collect and prepare OpenStreetMap road network data for the NGSIM US-101 study area.

Derives the study-area bounding box directly from the NGSIM US-101 GIS shapefile
(US-101.shp, California State Plane Zone 5 / EPSG:2229), queries OpenStreetMap via
OSMnx for relevant road categories, preserves original OSM tags, projects geometries
to UTM Zone 11N (EPSG:32611) for metric spatial analysis, exports standard WGS-84
GeoJSON to `data/road_network/us101_roads.geojson`, and generates a summary report.

Usage (from repository root):
    uv run python scripts/collect_us101_osm_roads.py
    uv run python scripts/collect_us101_osm_roads.py --shapefile data/raw/ngsim/US-101-LosAngeles-CA/us-101-gis-files/gis-files/US-101.shp --output data/road_network/us101_roads.geojson
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import geopandas as gpd
import osmnx as ox
from pyproj import Transformer
import requests

DEFAULT_SHAPEFILE = Path(
    "data/raw/ngsim/US-101-LosAngeles-CA/us-101-gis-files/gis-files/US-101.shp"
)
DEFAULT_OUTPUT_GEOJSON = Path("data/road_network/us101_roads.geojson")
DEFAULT_SUMMARY_PATH = Path("data/road_network/us101_roads_summary.txt")

# US-101.shp has no .prj file; NGSIM US-101 GIS data uses NAD83 / California zone 5 (ftUS).
DEFAULT_SOURCE_CRS = "EPSG:2229"
ANALYSIS_CRS = "EPSG:32611"  # WGS 84 / UTM zone 11N (meters, Los Angeles)
GEOJSON_CRS = "EPSG:4326"    # WGS 84 (RFC 7946 GeoJSON standard)

TARGET_HIGHWAY_TYPES: tuple[str, ...] = (
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "service",
    "motorway_link",
    "trunk_link",
)


def derive_study_bbox(
    shapefile_path: Path,
    source_crs: str = DEFAULT_SOURCE_CRS,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float], str]:
    """
    Inspect the NGSIM GIS shapefile and derive the study-area bounding box in EPSG:4326.

    Returns:
        (wgs84_bbox, raw_bounds, effective_source_crs)
        where wgs84_bbox is (west, south, east, north).
    """
    if not shapefile_path.is_file():
        raise FileNotFoundError(f"Shapefile not found: {shapefile_path}")

    gdf = gpd.read_file(shapefile_path)
    if gdf.empty:
        raise ValueError(f"Shapefile is empty: {shapefile_path}")

    effective_crs = str(gdf.crs) if gdf.crs is not None else source_crs
    minx, miny, maxx, maxy = [float(v) for v in gdf.total_bounds]

    transformer = Transformer.from_crs(effective_crs, GEOJSON_CRS, always_xy=True)
    west, south = transformer.transform(minx, miny)
    east, north = transformer.transform(maxx, maxy)

    return (west, south, east, north), (minx, miny, maxx, maxy), effective_crs


def normalize_osm_tag(value: object) -> object:
    """Convert list-valued OSM tags into deterministic semicolon-delimited strings for GeoJSON."""
    if isinstance(value, list):
        return ";".join(str(item) for item in value)
    return value


OVERPASS_ENDPOINTS: tuple[str, ...] = (
    "https://overpass-api.de/api",
    "https://overpass.private.coffee/api",
    "https://overpass.kumi.systems/api",
)


def fetch_osm_roads(
    bbox: tuple[float, float, float, float],
    timeout_s: int = 90,
) -> gpd.GeoDataFrame:
    """
    Retrieve OSM road edges within bbox for TARGET_HIGHWAY_TYPES using OSMnx.

    Preserves original OSM way tags by keeping simplify=False and retain_all=True.
    Tries multiple Overpass endpoints if one times out or is rate-limited.
    """
    ox.settings.requests_timeout = timeout_s
    ox.settings.use_cache = True
    ox.settings.log_console = False

    # Include useful OSM road attributes when present
    extra_tags = ["service", "lanes", "maxspeed", "oneway", "name", "ref", "access", "bridge", "tunnel"]
    for tag in extra_tags:
        if tag not in ox.settings.useful_tags_way:
            ox.settings.useful_tags_way.append(tag)

    highway_regex = "^(" + "|".join(TARGET_HIGHWAY_TYPES) + ")$"
    custom_filter = f'["highway"~"{highway_regex}"]'

    last_exc: Exception | None = None
    for endpoint in OVERPASS_ENDPOINTS:
        ox.settings.overpass_url = endpoint
        print(f"  Trying Overpass endpoint: {endpoint}", flush=True)
        try:
            graph = ox.graph_from_bbox(
                bbox=bbox,
                custom_filter=custom_filter,
                retain_all=True,
                truncate_by_edge=True,
                simplify=False,
            )
            edges_gdf = ox.graph_to_gdfs(graph, nodes=False, edges=True).reset_index()
            return edges_gdf
        except Exception as exc:
            last_exc = exc
            print(f"  Endpoint failed ({endpoint}): {exc}", file=sys.stderr, flush=True)

    raise RuntimeError(f"All Overpass endpoints failed. Last error: {last_exc}") from last_exc


def prepare_and_save_roads(
    edges_gdf: gpd.GeoDataFrame,
    output_geojson: Path,
) -> tuple[gpd.GeoDataFrame, dict]:
    """
    Project road geometries to ANALYSIS_CRS for metric calculations,
    export standard GeoJSON (EPSG:4326), and return summary metrics.
    """
    if edges_gdf.empty:
        raise ValueError("Retrieved OSM road network contains 0 features.")

    # Normalize any list-valued OSM tags for clean GeoJSON serialization
    for col in edges_gdf.columns:
        if col != "geometry":
            edges_gdf[col] = edges_gdf[col].map(normalize_osm_tag)

    # Project to UTM Zone 11N (EPSG:32611) for accurate metric spatial analysis
    edges_utm = edges_gdf.to_crs(ANALYSIS_CRS)
    edges_utm["length_m"] = edges_utm.geometry.length.round(3)
    edges_utm["analysis_crs"] = ANALYSIS_CRS

    # Compute category counts & lengths in projected CRS
    category_summary: dict[str, dict[str, float | int]] = {}
    for highway_type, group in edges_utm.groupby("highway", dropna=False):
        category_summary[str(highway_type)] = {
            "count": int(len(group)),
            "total_length_m": float(group["length_m"].sum()),
        }

    # Reproject back to WGS-84 (EPSG:4326) for RFC 7946 GeoJSON interoperability
    edges_out = edges_utm.to_crs(GEOJSON_CRS)

    output_geojson.parent.mkdir(parents=True, exist_ok=True)
    edges_out.to_file(output_geojson, driver="GeoJSON")

    summary = {
        "total_features": int(len(edges_out)),
        "total_length_m": float(edges_utm["length_m"].sum()),
        "utm_bounds": [float(v) for v in edges_utm.total_bounds],
        "wgs84_bounds": [float(v) for v in edges_out.total_bounds],
        "categories": category_summary,
        "columns": [c for c in edges_out.columns if c != "geometry"],
    }
    return edges_out, summary


def format_summary_report(
    shapefile_path: Path,
    effective_source_crs: str,
    raw_bounds: tuple[float, float, float, float],
    wgs84_bbox: tuple[float, float, float, float],
    output_geojson: Path,
    summary: dict,
) -> str:
    """Create a human-readable summary report of the collected OSM road network."""
    lines = [
        "=" * 78,
        "OSM ROAD NETWORK COLLECTION SUMMARY — US-101 NGSIM STUDY AREA",
        "=" * 78,
        f"Generated (UTC)    : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"Source Shapefile   : {shapefile_path.as_posix()}",
        f"Source CRS         : {effective_source_crs} (NAD83 / California Zone 5, ftUS)",
        f"Raw Bounds (ftUS)  : {raw_bounds}",
        f"Study BBox (WGS84) : west={wgs84_bbox[0]:.6f}, south={wgs84_bbox[1]:.6f}, "
        f"east={wgs84_bbox[2]:.6f}, north={wgs84_bbox[3]:.6f}",
        f"Analysis CRS       : {ANALYSIS_CRS} (WGS 84 / UTM zone 11N, meters)",
        f"Output GeoJSON CRS : {GEOJSON_CRS} (RFC 7946 standard)",
        f"Output File        : {output_geojson.as_posix()}",
        "",
        "1. ROAD CATEGORY COUNTS & LENGTHS",
        "-" * 78,
        f"Total Road Features : {summary['total_features']:,}",
        f"Total Road Length   : {summary['total_length_m']:,.2f} m "
        f"({summary['total_length_m'] / 1000.0:,.3f} km)",
        "",
        f"  {'OSM highway tag':<18} {'Features':>10} {'Total Length (m)':>18}",
        f"  {'-' * 18} {'-' * 10} {'-' * 18}",
    ]

    for cat in TARGET_HIGHWAY_TYPES:
        info = summary["categories"].get(cat, {"count": 0, "total_length_m": 0.0})
        lines.append(
            f"  {cat:<18} {info['count']:>10,} {info['total_length_m']:>18,.2f}"
        )

    other_cats = [c for c in summary["categories"] if c not in TARGET_HIGHWAY_TYPES]
    for cat in sorted(other_cats):
        info = summary["categories"][cat]
        lines.append(
            f"  {cat:<18} {info['count']:>10,} {info['total_length_m']:>18,.2f}"
        )

    lines.extend(
        [
            "",
            "2. PRESERVED ATTRIBUTE COLUMNS",
            "-" * 78,
            f"  {', '.join(summary['columns'])}",
            "",
            "3. IMPORTANT VALIDATION NOTE",
            "-" * 78,
            "  OSM highway=* tags are preserved as raw map attributes and are NOT",
            "  assumed to be ground-truth highway vs service-road classification labels.",
            "  Label mapping and validation against the study area will be performed",
            "  in a subsequent validation step.",
            "=" * 78,
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect OSM road network for the NGSIM US-101 study area."
    )
    parser.add_argument(
        "--shapefile",
        type=Path,
        default=DEFAULT_SHAPEFILE,
        help="Path to US-101.shp used to derive study-area bounds.",
    )
    parser.add_argument(
        "--source-crs",
        default=DEFAULT_SOURCE_CRS,
        help="Fallback CRS if shapefile has no .prj (default: EPSG:2229).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_GEOJSON,
        help="Output GeoJSON path.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY_PATH,
        help="Output summary report path.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=90,
        help="Overpass API request timeout in seconds.",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()

    try:
        wgs84_bbox, raw_bounds, effective_crs = derive_study_bbox(
            args.shapefile, source_crs=args.source_crs
        )
        print(f"Derived study bbox (EPSG:4326) from {args.shapefile}: {wgs84_bbox}")

        print("Querying OpenStreetMap via OSMnx...")
        edges_gdf = fetch_osm_roads(wgs84_bbox, timeout_s=args.timeout)

        _, summary = prepare_and_save_roads(edges_gdf, args.output)

        report_text = format_summary_report(
            shapefile_path=args.shapefile,
            effective_source_crs=effective_crs,
            raw_bounds=raw_bounds,
            wgs84_bbox=wgs84_bbox,
            output_geojson=args.output,
            summary=summary,
        )
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(report_text, encoding="utf-8")

        print(report_text)
        print(f"Saved GeoJSON -> {args.output}")
        print(f"Saved summary -> {args.summary}")
        return 0

    except (requests.RequestException, TimeoutError, ConnectionError, OSError) as exc:
        print(
            f"[ERROR] Network/Overpass API failure while fetching OSM data: {exc}\n"
            "Please check internet connectivity or retry later (Overpass API may be rate-limited).",
            file=sys.stderr,
        )
        return 2
    except Exception as exc:
        print(f"[ERROR] Failed to collect OSM road network: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
