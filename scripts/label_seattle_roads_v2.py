"""
Seattle OSM Road Network 3-Class Labeling Script — Version 2.

Incorporates independent audit findings without modifying any v1 outputs,
source OSM files, trajectory datasets, or evaluation results.

Reads (strictly read-only):
  - data/raw/osm/seattle/seattle_roads.geojson
  - data/labels/seattle/seattle_roads_labeled.geojson (for v1-to-v2 diff reporting)

Writes (new versioned paths):
  - data/labels/seattle/seattle_roads_labeled_v2.geojson
  - reports/seattle_road_label_mapping_report_v2.md

v2 Mapping Rules:
  1. Conflict check: If highway != 'service' AND a non-empty service=* sub-tag
     is present -> 'ambiguous' (reason recorded).
  2. highway in {'motorway', 'motorway_link'} -> 'highway'
  3. highway in {'trunk', 'trunk_link'} -> 'ambiguous'
  4. highway == 'service' with no service subtype -> 'service_road'
  5. highway == 'service' with service == 'alley' -> 'service_road'
  6. highway == 'service' with service in {'driveway', 'parking_aisle',
     'drive-through', 'emergency_access', 'slipway'} (or any other subtype) -> 'ambiguous'
  7. primary, secondary, tertiary, residential, link roads, missing, or
     unrecognized highway values -> 'ambiguous'

Note: These OSM-derived road classes are map-derived priors/categories,
NOT verified ground truth.

Usage:
    uv run python scripts/label_seattle_roads_v2.py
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
DEFAULT_V1_GEOJSON = Path("data/labels/seattle/seattle_roads_labeled.geojson")
DEFAULT_OUTPUT_GEOJSON = Path("data/labels/seattle/seattle_roads_labeled_v2.geojson")
DEFAULT_REPORT_PATH = Path("reports/seattle_road_label_mapping_report_v2.md")

HIGHWAY_CATEGORIES = {"motorway", "motorway_link"}
TRUNK_CATEGORIES = {"trunk", "trunk_link"}
OFFSTREET_SERVICE_SUBTYPES = {
    "driveway",
    "parking_aisle",
    "drive-through",
    "emergency_access",
    "slipway",
}
SURFACE_CATEGORIES = {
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


def classify_road_row_v2(highway_raw: object, tags: dict[str, str]) -> tuple[str, str, str]:
    """
    Map an OSM road feature to (road_class, label_rule, label_reason).
    Checks tag conflicts before applying category rules.
    """
    is_missing_hwy = pd.isna(highway_raw) or str(highway_raw).strip() == ""
    highway_val = "<missing>" if is_missing_hwy else str(highway_raw).strip()
    svc_sub_raw = tags.get("service")
    svc_sub = svc_sub_raw.strip() if isinstance(svc_sub_raw, str) and svc_sub_raw.strip() else None

    # 1. Conflict rule: non-service highway carrying a service=* subtype
    if highway_val != "service" and svc_sub is not None:
        return (
            "ambiguous",
            "conflict:highway_with_service_subtype",
            f"Conflicting tags: highway={highway_val} has service={svc_sub}",
        )

    if is_missing_hwy:
        return (
            "ambiguous",
            "osm_missing_highway",
            "Missing highway tag; classified as ambiguous",
        )

    # 2. Freeway / controlled-access highways
    if highway_val in HIGHWAY_CATEGORIES:
        return (
            "highway",
            f"osm_highway:{highway_val}",
            f"Controlled-access highway category ({highway_val})",
        )

    # 3. Trunk roads (demoted from highway to ambiguous in v2)
    if highway_val in TRUNK_CATEGORIES:
        return (
            "ambiguous",
            f"osm_trunk:{highway_val}",
            f"Trunk category ({highway_val}) includes surface/lower-speed arterials in Seattle; classified as ambiguous",
        )

    # 4-6. Service roads
    if highway_val == "service":
        if svc_sub is None:
            return (
                "service_road",
                "osm_service_general:unspecified",
                "highway=service with no service subtype",
            )
        if svc_sub == "alley":
            return (
                "service_road",
                "osm_service_through:alley",
                "highway=service with service=alley",
            )
        if svc_sub in OFFSTREET_SERVICE_SUBTYPES:
            return (
                "ambiguous",
                f"osm_service_offstreet:{svc_sub}",
                f"Off-street/special service subtype ({svc_sub}); classified as ambiguous",
            )
        return (
            "ambiguous",
            f"osm_service_other:{svc_sub}",
            f"Unrecognized service subtype ({svc_sub}); classified as ambiguous",
        )

    # 7. Surface arterials, collectors, residential, and any unrecognized values
    if highway_val in SURFACE_CATEGORIES:
        return (
            "ambiguous",
            f"osm_surface:{highway_val}",
            f"Surface arterial/collector/residential category ({highway_val}); classified as ambiguous",
        )

    return (
        "ambiguous",
        f"osm_unrecognized:{highway_val}",
        f"Unrecognized highway category ({highway_val}); classified as ambiguous",
    )


def build_v2_dataset(source_path: Path, output_path: Path, v1_path: Path) -> tuple[gpd.GeoDataFrame, list[str]]:
    """Build v2 labeled GeoJSON while strictly protecting source and v1 paths."""
    if not source_path.is_file():
        raise FileNotFoundError(f"Source GeoJSON not found: {source_path}")

    for protected in (source_path, v1_path):
        if output_path.resolve() == protected.resolve():
            raise ValueError(f"Refusing to overwrite protected file: {protected}")

    gdf = gpd.read_file(source_path)
    original_cols = list(gdf.columns)

    road_classes: list[str] = []
    label_rules: list[str] = []
    label_reasons: list[str] = []
    svc_subtypes: list[str | None] = []
    access_vals: list[str | None] = []
    maxspeed_vals: list[str | None] = []
    lanes_vals: list[str | None] = []
    oneway_vals: list[str | None] = []

    for hwy, ot in zip(gdf["highway"], gdf["other_tags"]):
        tags = parse_other_tags(ot)
        rc, rule, reason = classify_road_row_v2(hwy, tags)
        road_classes.append(rc)
        label_rules.append(rule)
        label_reasons.append(reason)
        svc_subtypes.append(tags.get("service"))
        access_vals.append(tags.get("access"))
        maxspeed_vals.append(tags.get("maxspeed"))
        lanes_vals.append(tags.get("lanes"))
        oneway_vals.append(tags.get("oneway"))

    v2 = gdf.copy()
    v2["road_class"] = road_classes
    v2["label_rule"] = label_rules
    v2["label_reason"] = label_reasons
    v2["osm_service_subtype"] = svc_subtypes
    v2["osm_access"] = access_vals
    v2["osm_maxspeed"] = maxspeed_vals
    v2["osm_lanes"] = lanes_vals
    v2["osm_oneway"] = oneway_vals

    output_path.parent.mkdir(parents=True, exist_ok=True)
    v2.to_file(output_path, driver="GeoJSON")
    return v2, original_cols


def generate_v2_report(
    v2: gpd.GeoDataFrame,
    original_cols: list[str],
    source_path: Path,
    v1_path: Path,
    output_path: Path,
    report_path: Path,
) -> str:
    """Generate v2 mapping report including source reconciliation and v1-to-v2 diff."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    src = gpd.read_file(source_path)
    utm = v2.to_crs(UTM_SEATTLE_CRS)
    utm["length_km"] = utm.geometry.length / 1000.0

    total_features = len(v2)
    total_km = float(utm["length_km"].sum())

    # Reconciliation checks against source
    same_count = len(src) == len(v2)
    same_ids = (src["osm_id"].values == v2["osm_id"].values).all()
    same_geoms = bool(src.geometry.geom_equals_exact(v2.geometry, tolerance=1e-7).all())
    invalid_geoms = int((~v2.geometry.is_valid).sum())
    empty_geoms = int(v2.geometry.is_empty.sum())
    null_classes = int(v2["road_class"].isna().sum())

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

    crosstab = pd.crosstab(v2["highway"], v2["road_class"]).reindex(
        columns=["highway", "service_road", "ambiguous"], fill_value=0
    )

    conflicts_df = v2[v2["label_rule"] == "conflict:highway_with_service_subtype"]

    # Compare v1 -> v2
    v1_diff_section: list[str] = []
    if v1_path.is_file():
        v1 = gpd.read_file(v1_path)
        if not (v1["osm_id"].values == v2["osm_id"].values).all():
            v1 = v1.set_index("osm_id").loc[v2["osm_id"]].reset_index()

        v1_counts = v1["road_class"].value_counts().to_dict()
        v2_counts = v2["road_class"].value_counts().to_dict()

        changed_mask = v1["road_class"].values != v2["road_class"].values
        n_changed = int(changed_mask.sum())

        transition_df = (
            pd.DataFrame(
                {
                    "v1_class": v1.loc[changed_mask, "road_class"].values,
                    "v2_class": v2.loc[changed_mask, "road_class"].values,
                    "highway": v2.loc[changed_mask, "highway"].values,
                    "osm_service_subtype": v2.loc[changed_mask, "osm_service_subtype"].fillna("<none>").values,
                    "v2_rule": v2.loc[changed_mask, "label_rule"].values,
                }
            )
            .value_counts()
            .reset_index(name="features")
        )

        v1_diff_section = [
            "## 4. Version 1 to Version 2 Differences",
            "",
            f"Comparing `{v1_path.as_posix()}` (v1) vs `{output_path.as_posix()}` (v2):",
            "",
            "| `road_class` | v1 Count | v2 Count | Net Delta |",
            "|---|---:|---:|---:|",
        ]
        for rc in ["highway", "service_road", "ambiguous"]:
            c1 = int(v1_counts.get(rc, 0))
            c2 = int(v2_counts.get(rc, 0))
            delta = c2 - c1
            sign = "+" if delta > 0 else ""
            v1_diff_section.append(f"| **{rc}** | {c1:,} | {c2:,} | {sign}{delta:,} |")

        v1_diff_section.extend([
            "",
            f"**Total features whose `road_class` changed (v1 → v2):** `{n_changed:,}`",
            "",
            "| v1 Class | v2 Class | OSM `highway` | `osm_service_subtype` | v2 Rule | Features |",
            "|---|---|---|---|---|---:|",
        ])
        for _, r in transition_df.iterrows():
            v1_diff_section.append(
                f"| `{r['v1_class']}` | `{r['v2_class']}` | `{r['highway']}` | `{r['osm_service_subtype']}` | `{r['v2_rule']}` | {int(r['features']):,} |"
            )
        v1_diff_section.append("")
    else:
        v1_diff_section = [
            "## 4. Version 1 to Version 2 Differences",
            "",
            f"v1 file not found at `{v1_path.as_posix()}`; skipped diff.",
            "",
        ]

    lines = [
        "# Seattle Road-Label Dataset Mapping Report — Version 2",
        "",
        f"**Generated:** {now_utc}  ",
        f"**Source GeoJSON (Unmodified):** `{source_path.as_posix()}`  ",
        f"**v1 Labeled GeoJSON (Unmodified):** `{v1_path.as_posix()}`  ",
        f"**v2 Labeled GeoJSON:** `{output_path.as_posix()}`  ",
        f"**CRS:** `{v2.crs}`  ",
        "",
        "> **Important Methodological Note:** These 3-class labels are deterministic OSM-tag-derived road categories (`highway`, `service_road`, `ambiguous`). They are **NOT** verified ground-truth trajectory labels, and no GNSS trajectory labels were modified.",
        "",
        "---",
        "",
        "## 1. v2 3-Class Mapping Summary",
        "",
        f"Total Road Features: **{total_features:,}**  ",
        f"Total Network Length: **{total_km:,.2f} km**  ",
        "",
        "| `road_class` | Feature Count | Share (%) | Total Length (km) | v2 Mapping Definition |",
        "|---|---:|---:|---:|---|",
    ]

    defs = {
        "highway": "`motorway`, `motorway_link` (with no conflicting `service=*` subtype)",
        "service_road": "`highway=service` with no `service` subtype or `service=alley`",
        "ambiguous": "`trunk`, `trunk_link`, surface arterials/collectors/residential, off-street `service` subtypes, conflicting `highway`+`service` tags, missing/unrecognized",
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
        "## 2. Breakdown by Rule (`label_rule`)",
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
        "## 3. OSM `highway` Category Cross-Tabulation & Tag Conflicts",
        "",
        "```",
        crosstab.to_string(),
        "```",
        "",
        f"**Conflicting `highway` + `service=*` features detected (`{len(conflicts_df)}`):**",
        "",
        "| `osm_id` | `highway` | `name` | `osm_service_subtype` | `road_class` | `label_reason` |",
        "|---|---|---|---|---|---|",
    ])
    for _, c in conflicts_df.iterrows():
        name_str = str(c["name"]) if pd.notna(c["name"]) else "(unnamed)"
        lines.append(
            f"| `{c['osm_id']}` | `{c['highway']}` | {name_str} | `{c['osm_service_subtype']}` | `{c['road_class']}` | {c['label_reason']} |"
        )

    lines.extend(["", "---", ""])
    lines.extend(v1_diff_section)
    lines.extend([
        "---",
        "",
        "## 5. Source Reconciliation & Integrity Verification",
        "",
        f"- **Feature count matches source (`41,552`):** `{same_count}` (`{total_features:,}`)",
        f"- **Exact `osm_id` order & set match with source:** `{same_ids}`",
        f"- **Exact geometry equality with source (`tol=1e-7 deg`):** `{same_geoms}`",
        f"- **Invalid / empty geometries:** `{invalid_geoms}` invalid, `{empty_geoms}` empty",
        f"- **Null `road_class` count:** `{null_classes}`",
        f"- **Preserved original columns ({len(original_cols)}):** `{', '.join(original_cols)}`",
        "- **Added v2 columns (8):** `road_class`, `label_rule`, `label_reason`, `osm_service_subtype`, `osm_access`, `osm_maxspeed`, `osm_lanes`, `osm_oneway`",
    ])

    report_text = "\n".join(lines) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    return report_text


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create v2 3-class labeled Seattle road GeoJSON.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_GEOJSON)
    parser.add_argument("--v1", type=Path, default=DEFAULT_V1_GEOJSON)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_GEOJSON)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    print(f"Loading source roads from {args.source}...", flush=True)
    v2, orig_cols = build_v2_dataset(args.source, args.output, args.v1)
    print(f"Saved v2 labeled GeoJSON ({len(v2):,} features) -> {args.output}", flush=True)

    report = generate_v2_report(v2, orig_cols, args.source, args.v1, args.output, args.report)
    print(f"Saved v2 mapping report -> {args.report}\n", flush=True)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
