"""
Seattle OSM Road Network 3-Class Labeling Script (highway, service_road, ambiguous).

Reads (strictly read-only):
  data/raw/osm/seattle/seattle_roads.geojson

Writes (isolated output location):
  data/labels/seattle/seattle_roads_labeled.geojson
  reports/seattle_road_label_mapping_report.md

Mapping Policy (verified Option A - Strict):
  - highway:
      OSM highway in {'motorway', 'motorway_link', 'trunk', 'trunk_link'}
  - service_road:
      OSM highway == 'service' AND parsed service=* sub-tag is either
      unspecified (missing) or 'alley'
  - ambiguous:
      1) Off-street/special highway=service sub-types:
         {'driveway', 'parking_aisle', 'drive-through', 'emergency_access', 'slipway'}
      2) Urban surface arterials, collectors, and local streets:
         {'primary', 'primary_link', 'secondary', 'secondary_link',
          'tertiary', 'tertiary_link', 'residential'}

All original geometry (EPSG:4326) and all 10 original OSM attribute columns
are preserved unchanged. No ML models are trained and no trajectory files
or existing evaluation reports are modified.

Usage:
    uv run python scripts/label_seattle_roads.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
import sys

import geopandas as gpd
import pandas as pd

DEFAULT_SOURCE_GEOJSON = Path("data/raw/osm/seattle/seattle_roads.geojson")
DEFAULT_OUTPUT_GEOJSON = Path("data/labels/seattle/seattle_roads_labeled.geojson")
DEFAULT_REPORT_PATH = Path("reports/seattle_road_label_mapping_report.md")

HIGHWAY_CATEGORIES = {"motorway", "motorway_link", "trunk", "trunk_link"}
OFFSTREET_SERVICE_SUBTYPES = {
    "driveway",
    "parking_aisle",
    "drive-through",
    "emergency_access",
    "slipway",
}
AMBIGUOUS_SURFACE_CATEGORIES = {
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "residential",
}

TAG_PATTERN = re.compile(r'"([^"]+)"=>"([^"]*)"')
UTM_SEATTLE_CRS = "EPSG:32610"


def parse_other_tags(tag_str: object) -> dict[str, str]:
    """Parse OSM HSTORE other_tags string into a key-value dict."""
    if not isinstance(tag_str, str) or not tag_str:
        return {}
    return dict(TAG_PATTERN.findall(tag_str))


def classify_road_row(highway_val: str, tags: dict[str, str]) -> tuple[str, str]:
    """Map an OSM road feature to (road_class, label_rule)."""
    if highway_val in HIGHWAY_CATEGORIES:
        return "highway", f"osm_highway:{highway_val}"

    if highway_val == "service":
        svc_sub = tags.get("service")
        if svc_sub in OFFSTREET_SERVICE_SUBTYPES:
            return "ambiguous", f"osm_service_offstreet:{svc_sub}"
        if svc_sub == "alley":
            return "service_road", "osm_service_through:alley"
        if svc_sub is None or svc_sub == "":
            return "service_road", "osm_service_general:unspecified"
        return "ambiguous", f"osm_service_other:{svc_sub}"

    if highway_val in AMBIGUOUS_SURFACE_CATEGORIES:
        return "ambiguous", f"osm_surface:{highway_val}"

    return "ambiguous", f"osm_unmapped:{highway_val}"


def apply_road_labels(source_path: Path, output_path: Path) -> tuple[gpd.GeoDataFrame, list[str]]:
    """Load source GeoJSON, apply 3-class labels, preserve all attributes, and write output."""
    if not source_path.is_file():
        raise FileNotFoundError(f"Source GeoJSON not found: {source_path}")

    # Safety check: never overwrite the source file
    if output_path.resolve() == source_path.resolve():
        raise ValueError("Output path must not be the same as source GeoJSON path.")

    gdf = gpd.read_file(source_path)
    original_cols = list(gdf.columns)

    parsed_tags = [parse_other_tags(val) for val in gdf["other_tags"]]

    road_classes: list[str] = []
    label_rules: list[str] = []
    svc_subtypes: list[str | None] = []
    access_vals: list[str | None] = []
    maxspeed_vals: list[str | None] = []
    lanes_vals: list[str | None] = []
    oneway_vals: list[str | None] = []

    for hwy, tags in zip(gdf["highway"].astype(str), parsed_tags):
        rc, rule = classify_road_row(hwy, tags)
        road_classes.append(rc)
        label_rules.append(rule)
        svc_subtypes.append(tags.get("service"))
        access_vals.append(tags.get("access"))
        maxspeed_vals.append(tags.get("maxspeed"))
        lanes_vals.append(tags.get("lanes"))
        oneway_vals.append(tags.get("oneway"))

    labeled = gdf.copy()
    labeled["road_class"] = road_classes
    labeled["label_rule"] = label_rules
    labeled["osm_service_subtype"] = svc_subtypes
    labeled["osm_access"] = access_vals
    labeled["osm_maxspeed"] = maxspeed_vals
    labeled["osm_lanes"] = lanes_vals
    labeled["osm_oneway"] = oneway_vals

    output_path.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_file(output_path, driver="GeoJSON")
    return labeled, original_cols


def generate_report(
    labeled: gpd.GeoDataFrame,
    original_cols: list[str],
    source_path: Path,
    output_path: Path,
    report_path: Path,
) -> str:
    """Write a comprehensive mapping and verification report."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    utm = labeled.to_crs(UTM_SEATTLE_CRS)
    utm["length_km"] = utm.geometry.length / 1000.0

    total_features = len(labeled)
    total_km = float(utm["length_km"].sum())

    class_summary = (
        utm.groupby("road_class")
        .agg(features=("road_class", "size"), length_km=("length_km", "sum"))
        .reindex(["highway", "service_road", "ambiguous"])
    )

    rule_summary = (
        utm.groupby(["road_class", "label_rule"])
        .agg(features=("label_rule", "size"), length_km=("length_km", "sum"))
        .reset_index()
        .sort_values(["road_class", "features"], ascending=[True, False])
    )

    crosstab = pd.crosstab(labeled["highway"], labeled["road_class"]).reindex(
        columns=["highway", "service_road", "ambiguous"], fill_value=0
    )

    lines = [
        "# Seattle Road-Label Dataset Mapping Report",
        "",
        f"**Generated:** {now_utc}  ",
        f"**Source GeoJSON (Unmodified):** `{source_path.as_posix()}`  ",
        f"**Labeled Output GeoJSON:** `{output_path.as_posix()}`  ",
        f"**CRS:** `{labeled.crs}` (Geometry 100% preserved)  ",
        "",
        "---",
        "",
        "## 1. 3-Class Mapping Summary",
        "",
        f"Total Road Features: **{total_features:,}**  ",
        f"Total Network Length: **{total_km:,.2f} km**  ",
        "",
        "| `road_class` | Feature Count | Share (%) | Total Length (km) | Mapping Definition |",
        "|---|---:|---:|---:|---|",
    ]

    defs = {
        "highway": "`motorway`, `motorway_link`, `trunk`, `trunk_link`",
        "service_road": "`highway=service` with `service` tag unspecified or `alley`",
        "ambiguous": "Surface arterials/collectors/residential + off-street `service` subtypes (`driveway`, `parking_aisle`, `drive-through`, `emergency_access`, `slipway`)",
    }
    for rc in ["highway", "service_road", "ambiguous"]:
        row = class_summary.loc[rc]
        cnt = int(row["features"])
        pct = cnt / total_features * 100.0
        km = float(row["length_km"])
        lines.append(f"| **{rc}** | {cnt:,} | {pct:.2f}% | {km:,.2f} km | {defs[rc]} |")

    lines.extend([
        "",
        "---",
        "",
        "## 2. Breakdown by Mapping Rule (`label_rule`)",
        "",
        "| `road_class` | `label_rule` | Feature Count | Length (km) |",
        "|---|---|---:|---:|",
    ])
    for _, r in rule_summary.iterrows():
        lines.append(
            f"| `{r['road_class']}` | `{r['label_rule']}` | {int(r['features']):,} | {r['length_km']:,.2f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. OSM `highway` Category Cross-Tabulation",
        "",
        "```",
        crosstab.to_string(),
        "```",
        "",
        "---",
        "",
        "## 4. Schema & Integrity Verification",
        "",
        f"- **Preserved Original Columns ({len(original_cols)}):** `{', '.join(original_cols)}`",
        "- **Added Columns (7):** `road_class`, `label_rule`, `osm_service_subtype`, `osm_access`, `osm_maxspeed`, `osm_lanes`, `osm_oneway`",
        f"- **Invalid / Empty Geometries:** `{(~labeled.geometry.is_valid).sum()}` invalid, `{labeled.geometry.is_empty.sum()}` empty",
        f"- **Null `road_class`:** `{labeled['road_class'].isna().sum()}`",
        "- **Isolation Guarantee:** Source files under `data/raw/osm/seattle/`, processed trajectory datasets under `data/processed/`, and prior evaluation reports remain untouched.",
    ])

    report_text = "\n".join(lines) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    return report_text


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create 3-class labeled Seattle road GeoJSON.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_GEOJSON)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_GEOJSON)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    print(f"Loading source roads from {args.source}...", flush=True)
    labeled, orig_cols = apply_road_labels(args.source, args.output)
    print(f"Saved labeled GeoJSON ({len(labeled):,} features) -> {args.output}", flush=True)

    report = generate_report(labeled, orig_cols, args.source, args.output, args.report)
    print(f"Saved mapping report -> {args.report}\n", flush=True)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
