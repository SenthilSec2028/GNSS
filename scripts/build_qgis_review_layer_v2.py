"""
Build a QGIS-Ready Point GeoPackage Layer from the Automated Preliminary Review CSV.

Reads (strictly read-only):
  data/labels/seattle/amazon_gnss_manual_review_sample_v2_auto_review.csv

Writes:
  data/labels/seattle/amazon_gnss_manual_review_layer_v2.gpkg (layer: manual_review_points)

Preserves all 200 rows, keeps `human_review_label` and `reviewer_notes` strictly
blank, sets CRS to EPSG:4326 using (lon_deg, lat_deg), and adds `review_priority`
and `priority_reason` to guide human verification.

Note: `auto_review_label` and `prior_road_class` are NOT verified ground truth.

Usage:
    uv run python scripts/build_qgis_review_layer_v2.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import geopandas as gpd
import pandas as pd
import shapely

DEFAULT_INPUT_CSV = Path("data/labels/seattle/amazon_gnss_manual_review_sample_v2_auto_review.csv")
DEFAULT_OUTPUT_GPKG = Path("data/labels/seattle/amazon_gnss_manual_review_layer_v2.gpkg")
LAYER_NAME = "manual_review_points"

OVERPASS_TUNNEL_KEYWORDS = ("tunnel", "overpass", "portal", "perpendicular")


def assign_review_priority(row: pd.Series) -> tuple[str, str]:
    """Assign mutually exclusive review priority and human-readable reason."""
    auto_lbl = str(row["auto_review_label"])
    prior_lbl = str(row["prior_road_class"])
    conf = str(row["review_confidence"])
    notes_lower = str(row["evidence_notes"]).lower()
    stratum = str(row["sample_stratum"])

    reasons: list[str] = []
    if auto_lbl != prior_lbl:
        reasons.append("auto_prior_conflict")
    if auto_lbl == "service_road":
        reasons.append("auto_service_road")
    if conf == "low":
        reasons.append("low_visual_confidence")
    if any(k in notes_lower for k in OVERPASS_TUNNEL_KEYWORDS):
        reasons.append("overpass_tunnel_or_crossing")
    if conf == "medium" and "auto_service_road" not in reasons:
        reasons.append("medium_visual_confidence")
    if stratum == "ref_prec_disagreement":
        reasons.append("ref_prec_disagreement_pair")

    if auto_lbl != prior_lbl:
        return "P1_conflict_with_prior", ";".join(reasons)
    if auto_lbl == "service_road":
        return "P2_service_road_check", ";".join(reasons)
    if conf == "low" or any(k in notes_lower for k in OVERPASS_TUNNEL_KEYWORDS):
        return "P3_low_conf_or_overpass_tunnel", ";".join(reasons)
    if conf == "medium" or stratum == "ref_prec_disagreement":
        return "P4_medium_conf_or_disagreement", ";".join(reasons)
    return "P5_standard_agreement", "high_conf_agreement_spot_check"


def build_qgis_layer(input_csv: Path, output_gpkg: Path) -> gpd.GeoDataFrame:
    """Create the EPSG:4326 Point GeoPackage layer."""
    if not input_csv.is_file():
        raise FileNotFoundError(f"Auto-review CSV not found: {input_csv}")

    df = pd.read_csv(
        input_csv,
        dtype={
            "matched_osm_id": str,
            "counterpart_matched_osm_id": str,
            "human_review_label": str,
            "reviewer_notes": str,
            "osm_service_subtype": str,
            "matched_name": str,
        },
        keep_default_na=False,
    )

    if len(df) != 200:
        raise ValueError(f"Expected 200 rows, got {len(df)}")
    if not (df["human_review_label"] == "").all():
        raise ValueError("Expected blank human_review_label in auto-review CSV")
    if not (df["reviewer_notes"] == "").all():
        raise ValueError("Expected blank reviewer_notes in auto-review CSV")

    priorities: list[str] = []
    reasons: list[str] = []
    for _, row in df.iterrows():
        p, r = assign_review_priority(row)
        priorities.append(p)
        reasons.append(r)

    export_df = pd.DataFrame(
        {
            "review_id": df["review_id"],
            "review_priority": priorities,
            "priority_reason": reasons,
            "trajectory_id": df["trajectory_id"],
            "stream": df["stream"],
            "sample_stratum": df["sample_stratum"],
            "gps_week": df["gps_week"].astype(int),
            "gps_tow_sec": df["gps_tow_sec"].astype(float),
            "lat_deg": df["lat_deg"].astype(float),
            "lon_deg": df["lon_deg"].astype(float),
            "sog_mps": df["sog_mps"].astype(float),
            "cog_deg": df["cog_deg"].astype(float),
            "auto_review_label": df["auto_review_label"],
            "auto_review_confidence": df["review_confidence"],
            "evidence_source": df["evidence_source"],
            "evidence_notes": df["evidence_notes"],
            "prior_road_class": df["prior_road_class"],
            "prior_label_rule": df["prior_label_rule"],
            "matched_osm_id": df["matched_osm_id"],
            "matched_highway": df["matched_highway"],
            "matched_name": df["matched_name"],
            "osm_service_subtype": df["osm_service_subtype"],
            "snap_distance_m": df["snap_distance_m"].astype(float),
            "confidence_score": df["confidence_score"].astype(float),
            "ambiguity_margin_m": df["ambiguity_margin_m"].astype(float),
            "cand_count": df["cand_count"].astype(int),
            "flag_ref_prec_class_disagreement": df["flag_ref_prec_class_disagreement"].astype(str) == "True",
            "prior_provenance": df["prior_provenance"],
            "human_review_label": df["human_review_label"],
            "reviewer_notes": df["reviewer_notes"],
        }
    )

    geometries = shapely.points(export_df["lon_deg"].to_numpy(), export_df["lat_deg"].to_numpy())
    gdf = gpd.GeoDataFrame(export_df, geometry=geometries, crs="EPSG:4326")

    output_gpkg.parent.mkdir(parents=True, exist_ok=True)
    if output_gpkg.exists():
        output_gpkg.unlink()
    gdf.to_file(output_gpkg, layer=LAYER_NAME, driver="GPKG")
    return gdf


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build QGIS GeoPackage review layer.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_GPKG)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    gdf = build_qgis_layer(args.input, args.output)
    print(f"Saved QGIS GeoPackage ({len(gdf)} points, CRS={gdf.crs}) -> {args.output} [layer={LAYER_NAME}]")
    print("\nreview_priority counts:")
    print(gdf["review_priority"].value_counts().sort_index().to_string())
    print("\nVerify human fields blank:", int((gdf["human_review_label"] == "").sum()), "/", len(gdf))
    return 0


if __name__ == "__main__":
    sys.exit(main())
