"""
Prepare Seattle Human-Review Road-Labeling Queue (v1).

Official Project Title:
    DEVELOPING MAP-MATCHING: AI-ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD

Objectives:
  - Maximize distinct `service_road` OSM road IDs and corridor diversity (prioritizing
    100% of precision-stream `service_road` and off-street `highway=service` OSM IDs).
  - Deduplicate strictly to 1 representative precision 1 Hz anchor observation per unique
    `matched_osm_id` so multiple GNSS epochs on the same road are never miscounted as
    independent road examples.
  - Keep ramps (`motorway_link`), motorway mainlines (`motorway`), general service roads,
    alleys, driveways, parking aisles, and surface connectors separately identifiable.
  - Preserve `auto_review_label` (if previously assessed) strictly for comparison; NEVER
    copy `auto_review_label` or `osm_prior_road_class` into `human_review_label`.
  - Leave `human_review_label`, `verification_source`, and `reviewer_notes` blank and
    set `review_status = "needs_review"` on every row.
  - Refuses to overwrite existing files or modify any completed inputs/reports.

Outputs (new v1 queue artifacts only):
  - data/labels/seattle/seattle_human_review_queue_v1.csv
  - reports/seattle_human_review_queue_report.md

Usage:
    uv run python scripts/prepare_seattle_human_review_queue.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely import STRtree

DEFAULT_TRAJ_LABELS_CSV = Path("data/labels/seattle/amazon_gnss_trajectory_labels_v2.csv")
DEFAULT_FEATURES_V2_CSV = Path("data/processed/amazon_gnss/amazon_gnss_features_v2.csv")
DEFAULT_AUTO_REVIEW_CSV = Path("data/labels/seattle/amazon_gnss_manual_review_sample_v2_auto_review.csv")
DEFAULT_ROADS_GEOJSON = Path("data/labels/seattle/seattle_roads_labeled_v2.geojson")
DEFAULT_OUTPUT_CSV = Path("data/labels/seattle/seattle_human_review_queue_v1.csv")
DEFAULT_REPORT_PATH = Path("reports/seattle_human_review_queue_report.md")

UTM_CRS = "EPSG:32610"
WGS84_CRS = "EPSG:4326"
CORRIDOR_GRID_SIZE_M = 1500.0
NEARBY_RADIUS_M = 75.0
TARGET_HIGHWAY_IDS = 50
TARGET_SURFACE_AMBIG_IDS = 29  # + 15 off-street service = 44 ambiguous prior + 26 service_road + 50 highway = 120


def parse_hstore_tag(other_tags: object, key: str) -> str:
    """Extract a tag value from OSM GeoJSON `other_tags` hstore string if present."""
    if not isinstance(other_tags, str) or not other_tags:
        return ""
    m = re.search(rf'"{re.escape(key)}"=>"([^"]*)"', other_tags)
    return m.group(1).strip() if m else ""


def classify_road_role(osm_highway: str, osm_service_subtype: str, v2_label_rule: str) -> str:
    """Keep ramps, mainlines, frontage/general service, alleys, driveways, parking aisles, and links distinct."""
    hw = (osm_highway or "").strip().lower()
    sub = (osm_service_subtype or "").strip().lower()
    rule = (v2_label_rule or "").strip().lower()

    if hw == "motorway":
        return "motorway_mainline"
    if hw == "motorway_link":
        return "motorway_link_ramp"
    if hw == "service":
        if sub == "alley" or "alley" in rule:
            return "service_through_alley"
        if sub == "parking_aisle" or "parking_aisle" in rule:
            return "service_offstreet_parking_aisle"
        if sub == "driveway" or "driveway" in rule:
            return "service_offstreet_driveway"
        if sub:
            return f"service_offstreet_{sub}"
        return "service_general_or_frontage"
    if hw.endswith("_link"):
        return f"surface_connector_{hw}"
    if hw in {"trunk", "primary", "secondary", "tertiary", "residential"}:
        return f"surface_{hw}"
    return f"other_{hw or 'unknown'}"


def assign_corridor_zones(lats: np.ndarray, lons: np.ndarray, grid_m: float = CORRIDOR_GRID_SIZE_M) -> list[str]:
    """Assign deterministic, non-chaining 1.5 km metric UTM Zone 10N corridor grid IDs."""
    tf = Transformer.from_crs(WGS84_CRS, UTM_CRS, always_xy=True)
    xs, ys = tf.transform(lons, lats)
    gx = np.floor(xs / grid_m).astype(int)
    gy = np.floor(ys / grid_m).astype(int)
    return [f"UTM10N_1500M_E{e}_N{n}" for e, n in zip(gx, gy)]


def compute_nearby_context(
    target_osm_ids: list[str],
    roads_utm: gpd.GeoDataFrame,
    radius_m: float = NEARBY_RADIUS_M,
) -> dict[str, dict[str, object]]:
    """Compute geometric length, centroid, WKT, and nearby road names within radius_m."""
    tree = STRtree(roads_utm.geometry.values)
    roads_by_id = roads_utm.set_index("osm_id_str")
    roads_wgs = roads_utm.to_crs(WGS84_CRS).set_index("osm_id_str")
    tf_back = Transformer.from_crs(UTM_CRS, WGS84_CRS, always_xy=True)

    results: dict[str, dict[str, object]] = {}
    for oid in target_osm_ids:
        if oid not in roads_by_id.index:
            results[oid] = {
                "road_length_m": np.nan,
                "road_centroid_lat": np.nan,
                "road_centroid_lon": np.nan,
                "road_geometry_wkt": "",
                "nearby_roads_within_75m": "",
            }
            continue

        row_utm = roads_by_id.loc[oid]
        if isinstance(row_utm, pd.DataFrame):
            row_utm = row_utm.iloc[0]
        geom_utm = row_utm.geometry
        cent_utm = geom_utm.centroid
        c_lon, c_lat = tf_back.transform(cent_utm.x, cent_utm.y)

        geom_wgs = roads_wgs.loc[oid].geometry
        if isinstance(geom_wgs, pd.Series):
            geom_wgs = geom_wgs.iloc[0]

        cand_idxs = tree.query(geom_utm.buffer(radius_m))
        nearby_items: list[tuple[float, str]] = []
        seen_labels: set[str] = set()
        for idx in cand_idxs:
            other = roads_utm.iloc[idx]
            other_id = str(other["osm_id_str"])
            if other_id == oid:
                continue
            dist = float(geom_utm.distance(other.geometry))
            if dist > radius_m:
                continue
            o_name = str(other["name"]).strip() if pd.notna(other["name"]) and str(other["name"]).strip() else "(unnamed)"
            o_hw = str(other["highway"]).strip() if pd.notna(other["highway"]) else "unknown"
            o_sub = str(other["osm_service_subtype"]).strip() if pd.notna(other["osm_service_subtype"]) and str(other["osm_service_subtype"]).strip() else ""
            tag_label = f"{o_hw}:{o_sub}" if o_sub else o_hw
            label_key = f"{o_name}|{tag_label}"
            if label_key in seen_labels:
                continue
            seen_labels.add(label_key)
            nearby_items.append((dist, f"{o_name} [{tag_label}, {dist:.0f}m, osm:{other_id}]"))

        nearby_items.sort(key=lambda x: x[0])
        results[oid] = {
            "road_length_m": round(float(geom_utm.length), 2),
            "road_centroid_lat": round(float(c_lat), 7),
            "road_centroid_lon": round(float(c_lon), 7),
            "road_geometry_wkt": geom_wgs.wkt,
            "nearby_roads_within_75m": "; ".join(text for _, text in nearby_items[:3]),
        }
    return results


def pick_representative_epoch(
    grp: pd.DataFrame,
    auto_prec_by_osm: dict[str, dict],
) -> pd.Series:
    """
    Choose ONE representative 1 Hz precision anchor observation for a unique `matched_osm_id`.
    If this `matched_osm_id` already has a `stream=precision` entry in the v2 auto-review sample,
    select that exact observation key to maintain continuity; otherwise pick the highest-confidence,
    lowest-snap-distance 1 Hz anchor observation.
    """
    oid = str(int(grp["prec_matched_osm_id"].iloc[0]))
    if oid in auto_prec_by_osm:
        ar_row = auto_prec_by_osm[oid]
        exact = grp[
            (grp["trajectory_id"] == ar_row["trajectory_id"])
            & (grp["gps_week"] == int(ar_row["gps_week"]))
            & (np.isclose(grp["gps_tow_sec"], float(ar_row["gps_tow_sec"]), atol=1e-6))
        ]
        if len(exact) >= 1:
            return exact.iloc[0]

    ordered = grp.sort_values(
        by=["prec_conf_score", "prec_snap_dist_m", "gps_tow_sec"],
        ascending=[False, True, True],
    )
    return ordered.iloc[0]


def select_diverse_pool(
    candidates: list[dict],
    target_n: int,
    priority_osm_ids: set[str],
    subgroup_key: str,
    must_include_ids: set[str] | None = None,
) -> list[dict]:
    """Greedily pick up to `target_n` unique road IDs maximizing subgroup, corridor zone, and trajectory spread."""
    selected: list[dict] = []
    seen_ids: set[str] = set()
    used_zones: dict[str, int] = {}
    used_trajs: dict[str, int] = {}
    used_subgroups: dict[str, int] = {}
    must_ids = must_include_ids or set()

    def register(item: dict) -> None:
        oid = item["matched_osm_id"]
        if oid in seen_ids:
            return
        selected.append(item)
        seen_ids.add(oid)
        z = item["corridor_zone_id"]
        t = item["trajectory_id"]
        sg = str(item[subgroup_key])
        used_zones[z] = used_zones.get(z, 0) + 1
        used_trajs[t] = used_trajs.get(t, 0) + 1
        used_subgroups[sg] = used_subgroups.get(sg, 0) + 1

    # Step 1: Mandatory items (e.g., all prior auto=service_road and primary_link connectors)
    for item in candidates:
        if item["matched_osm_id"] in must_ids and len(selected) < target_n:
            register(item)

    # Step 2: Greedily diversify within priority items, then remaining items
    for tier_pool in (
        [c for c in candidates if c["matched_osm_id"] in priority_osm_ids and c["matched_osm_id"] not in seen_ids],
        [c for c in candidates if c["matched_osm_id"] not in seen_ids],
    ):
        pool = list(tier_pool)
        while len(selected) < target_n and pool:
            pool.sort(
                key=lambda c: (
                    used_subgroups.get(str(c[subgroup_key]), 0),
                    used_zones.get(c["corridor_zone_id"], 0),
                    used_trajs.get(c["trajectory_id"], 0),
                    -int(c["precision_anchor_count_1hz"]),
                    int(c["matched_osm_id"]),
                )
            )
            chosen = pool.pop(0)
            register(chosen)

    return selected


def build_human_review_queue(
    traj_labels_csv: Path,
    features_v2_csv: Path,
    auto_review_csv: Path,
    roads_geojson: Path,
    output_csv: Path,
    report_path: Path,
) -> None:
    if output_csv.exists():
        raise FileExistsError(f"Refusing to overwrite existing review queue CSV: {output_csv}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing report file: {report_path}")

    for src in (traj_labels_csv, features_v2_csv, auto_review_csv, roads_geojson):
        if not src.is_file():
            raise FileNotFoundError(f"Required project input not found: {src}")

    print("Loading precision trajectory labels and 1 Hz feature anchors...", flush=True)
    tl_cols = [
        "trajectory_id",
        "gps_week",
        "gps_tow_sec",
        "prec_lat_deg",
        "prec_lon_deg",
        "prec_sog_mps",
        "prec_cog_deg",
        "prec_ehpe_m",
        "prec_matched_highway",
        "prec_matched_osm_id",
        "prec_matched_name",
        "prec_snap_dist_m",
        "prec_conf_score",
        "prec_ambiguity_m",
        "prec_v2_road_class",
        "prec_v2_label_rule",
        "ref_v2_road_class",
        "flag_ref_prec_class_disagreement",
    ]
    tl_df = pd.read_csv(traj_labels_csv, usecols=tl_cols, low_memory=False)
    feat_df = pd.read_csv(
        features_v2_csv,
        usecols=["trajectory_id", "gps_week", "gps_tow_sec", "epoch_idx_in_traj", "is_1hz_anchor"],
        low_memory=False,
    )
    merged_all = tl_df.merge(
        feat_df,
        on=["trajectory_id", "gps_week", "gps_tow_sec"],
        how="inner",
        validate="one_to_one",
    )

    # Filter strictly to 1 Hz anchor precision rows with valid matched_osm_id
    anchors = merged_all[merged_all["is_1hz_anchor"] & merged_all["prec_matched_osm_id"].notna()].copy()
    anchors["osm_id_str"] = anchors["prec_matched_osm_id"].astype(np.int64).astype(str)

    # 10 Hz total counts per osm_id for context metadata
    epoch_counts_10hz = (
        merged_all.loc[merged_all["prec_matched_osm_id"].notna(), "prec_matched_osm_id"]
        .astype(np.int64)
        .astype(str)
        .value_counts()
        .to_dict()
    )

    # Load existing auto_review (strictly for preserving comparison metadata — NEVER copied to human_review_label)
    ar_df = pd.read_csv(auto_review_csv, low_memory=False)
    ar_prec = ar_df[ar_df["stream"] == "precision"].copy()
    auto_prec_by_osm: dict[str, dict] = {}
    for _, row in ar_prec.iterrows():
        oid = str(int(row["matched_osm_id"]))
        # Keep first precision auto-review record if multiple existed for one road
        auto_prec_by_osm.setdefault(oid, row.to_dict())

    # Load Seattle OSM road network v2 for attributes and spatial context
    print("Loading Seattle OSM v2 road network and indexing nearby context...", flush=True)
    roads_gdf = gpd.read_file(roads_geojson)
    roads_gdf["osm_id_str"] = roads_gdf["osm_id"].astype(str)
    roads_gdf["osm_ref"] = roads_gdf["other_tags"].apply(lambda s: parse_hstore_tag(s, "ref"))
    roads_gdf["osm_bridge"] = roads_gdf["other_tags"].apply(lambda s: parse_hstore_tag(s, "bridge"))
    roads_gdf["osm_tunnel"] = roads_gdf["other_tags"].apply(lambda s: parse_hstore_tag(s, "tunnel"))
    roads_by_id = roads_gdf.set_index("osm_id_str")
    roads_utm = roads_gdf.to_crs(UTM_CRS)

    # Summarize every unique precision 1 Hz matched_osm_id
    road_records: list[dict] = []
    for oid, grp in anchors.groupby("osm_id_str", sort=True):
        rep = pick_representative_epoch(grp, auto_prec_by_osm)
        trajs_all = sorted(grp["trajectory_id"].unique().tolist())
        osm_hw = str(rep["prec_matched_highway"]) if pd.notna(rep["prec_matched_highway"]) else ""
        prior_cls = str(rep["prec_v2_road_class"])
        prior_rule = str(rep["prec_v2_label_rule"])
        has_disagree = bool(grp["flag_ref_prec_class_disagreement"].any())

        osm_meta = roads_by_id.loc[oid] if oid in roads_by_id.index else None
        if isinstance(osm_meta, pd.DataFrame):
            osm_meta = osm_meta.iloc[0]

        def get_meta(col: str) -> str:
            if osm_meta is None or col not in osm_meta.index:
                return ""
            val = osm_meta[col]
            return "" if pd.isna(val) else str(val).strip()

        osm_name = get_meta("name")
        if not osm_name and pd.notna(rep["prec_matched_name"]):
            osm_name = str(rep["prec_matched_name"]).strip()

        osm_sub = get_meta("osm_service_subtype")
        osm_ref = get_meta("osm_ref")
        role_cat = classify_road_role(osm_hw, osm_sub, prior_rule)

        ar_info = auto_prec_by_osm.get(oid)
        prior_ar_id = str(ar_info["review_id"]) if ar_info else ""
        prior_ar_label = str(ar_info["auto_review_label"]) if ar_info else "unreviewed_by_auto"
        prior_ar_conf = str(ar_info["review_confidence"]) if ar_info else ""
        prior_ar_status = "weak_unverified_auto_assessment" if ar_info else "not_in_auto_review_sample"

        road_records.append(
            {
                "matched_osm_id": oid,
                "trajectory_id": str(rep["trajectory_id"]),
                "observed_trajectories": ",".join(trajs_all),
                "n_trajectories": len(trajs_all),
                "precision_epoch_count_10hz": int(epoch_counts_10hz.get(oid, len(grp))),
                "precision_anchor_count_1hz": int(len(grp)),
                "stream": "precision",
                "gps_week": int(rep["gps_week"]),
                "gps_tow_sec": round(float(rep["gps_tow_sec"]), 3),
                "epoch_idx_in_traj": int(rep["epoch_idx_in_traj"]),
                "is_1hz_anchor": True,
                "prec_lat_deg": round(float(rep["prec_lat_deg"]), 7),
                "prec_lon_deg": round(float(rep["prec_lon_deg"]), 7),
                "prec_sog_mps": round(float(rep["prec_sog_mps"]), 3),
                "prec_cog_deg": round(float(rep["prec_cog_deg"]), 2),
                "prec_ehpe_m": round(float(rep["prec_ehpe_m"]), 3),
                "prec_snap_dist_m": round(float(rep["prec_snap_dist_m"]), 3),
                "prec_conf_score": round(float(rep["prec_conf_score"]), 4),
                "prec_ambiguity_m": round(float(rep["prec_ambiguity_m"]), 3),
                "osm_highway": osm_hw,
                "osm_name": osm_name,
                "osm_ref": osm_ref,
                "osm_service_subtype": osm_sub,
                "osm_bridge": get_meta("osm_bridge"),
                "osm_tunnel": get_meta("osm_tunnel"),
                "osm_oneway": get_meta("osm_oneway"),
                "osm_lanes": get_meta("osm_lanes"),
                "osm_maxspeed": get_meta("osm_maxspeed"),
                "osm_access": get_meta("osm_access"),
                "road_role_category": role_cat,
                "osm_prior_road_class": prior_cls,
                "osm_prior_label_rule": prior_rule,
                "ref_prior_road_class_at_epoch": str(rep["ref_v2_road_class"]),
                "flag_any_ref_prec_disagreement_on_road": has_disagree,
                "prior_auto_review_id": prior_ar_id,
                "prior_auto_review_label": prior_ar_label,
                "prior_auto_review_confidence": prior_ar_conf,
                "prior_auto_review_status": prior_ar_status,
            }
        )

    all_roads_df = pd.DataFrame(road_records)
    all_roads_df["corridor_zone_id"] = assign_corridor_zones(
        all_roads_df["prec_lat_deg"].to_numpy(), all_roads_df["prec_lon_deg"].to_numpy()
    )
    records = all_roads_df.to_dict("records")

    # Bucket 1: ALL 26 precision service_road prior OSM IDs
    sr_candidates = [r for r in records if r["osm_prior_road_class"] == "service_road"]

    # Bucket 2: ALL 15 off-street highway=service OSM IDs (driveway, parking_aisle)
    offstreet_candidates = [
        r for r in records if r["osm_prior_road_class"] == "ambiguous" and r["osm_highway"] == "service"
    ]

    # Bucket 3: Diverse 50 highway candidates (priority to precision auto_review highways + corridor/ramp spread)
    hw_pool = [r for r in records if r["osm_prior_road_class"] == "highway"]
    hw_priority = {r["matched_osm_id"] for r in hw_pool if r["prior_auto_review_id"] != ""}
    hw_selected = select_diverse_pool(hw_pool, TARGET_HIGHWAY_IDS, hw_priority, subgroup_key="road_role_category")

    # Bucket 4: Diverse surface/link ambiguous & conflict candidates (priority to primary_link + auto=service_road + auto_review ambiguous)
    surface_pool = [
        r for r in records if r["osm_prior_road_class"] == "ambiguous" and r["osm_highway"] != "service"
    ]
    surface_must = {
        r["matched_osm_id"]
        for r in surface_pool
        if (r["osm_highway"] == "primary_link" or r["prior_auto_review_label"] == "service_road")
    }
    surface_priority = {
        r["matched_osm_id"]
        for r in surface_pool
        if r["prior_auto_review_id"] != ""
    }
    surface_selected = select_diverse_pool(
        surface_pool,
        TARGET_SURFACE_AMBIG_IDS,
        surface_priority,
        subgroup_key="road_role_category",
        must_include_ids=surface_must,
    )

    queue_records = sr_candidates + offstreet_candidates + hw_selected + surface_selected

    # Enrich selected candidate roads with geometry, WKT, URLs, and nearby context within 75 m
    print(f"Computing geometry & 75 m road context for {len(queue_records)} unique road IDs...", flush=True)
    selected_ids = [r["matched_osm_id"] for r in queue_records]
    ctx_map = compute_nearby_context(selected_ids, roads_utm, radius_m=NEARBY_RADIUS_M)

    for rec in queue_records:
        oid = rec["matched_osm_id"]
        cinfo = ctx_map[oid]
        rec.update(cinfo)
        rec["osm_way_url"] = f"https://www.openstreetmap.org/way/{oid}"
        rec["osm_map_url"] = (
            f"https://www.openstreetmap.org/?mlat={rec['prec_lat_deg']:.7f}&mlon={rec['prec_lon_deg']:.7f}"
            f"#map=18/{rec['prec_lat_deg']:.7f}/{rec['prec_lon_deg']:.7f}"
        )
        # Human-readable corridor label from observed osm_ref / primary named context + UTM zone
        if rec["osm_ref"]:
            corr_tag = rec["osm_ref"]
        elif rec["osm_name"]:
            corr_tag = rec["osm_name"]
        elif rec["nearby_roads_within_75m"]:
            corr_tag = rec["nearby_roads_within_75m"].split("[")[0].strip()
        else:
            corr_tag = "unnamed_local"
        rec["corridor_context_label"] = f"{corr_tag} ({rec['corridor_zone_id']})"
        rec["aerial_imagery_reference"] = (
            "Inspect in QGIS at (prec_lat_deg, prec_lon_deg) or OSM URLs using independent aerial/street-level imagery "
            "(see docs/seattle_manual_review_guide.md); no imagery inspected during queue generation"
        )

        # Triage priority for review order (service-road diversity first)
        if rec["osm_prior_road_class"] == "service_road":
            rec["review_priority_tier"] = "P1_service_road_candidate"
        elif rec["prior_auto_review_label"] == "service_road" or rec["osm_highway"] == "service":
            rec["review_priority_tier"] = "P2_offstreet_service_or_auto_service_check"
        elif rec["flag_any_ref_prec_disagreement_on_road"] or rec["osm_highway"].endswith("_link"):
            rec["review_priority_tier"] = "P3_ramp_connector_or_disagreement"
        else:
            rec["review_priority_tier"] = "P4_highway_mainline_or_surface_baseline"

        # Strictly blank human-review columns; never copy auto_review_label
        rec["human_review_label"] = ""
        rec["verification_source"] = ""
        rec["reviewer_notes"] = ""
        rec["review_status"] = "needs_review"

    queue_df = pd.DataFrame(queue_records)
    queue_df = queue_df.sort_values(
        by=["review_priority_tier", "corridor_zone_id", "trajectory_id", "gps_tow_sec"]
    ).reset_index(drop=True)
    queue_df.insert(0, "queue_id", [f"HRQ_{i + 1:04d}" for i in range(len(queue_df))])

    # Final uniqueness & safety checks before saving
    assert queue_df["matched_osm_id"].nunique() == len(queue_df), "Duplicate matched_osm_id in queue!"
    assert (queue_df["human_review_label"] == "").all(), "human_review_label must be blank!"
    assert (queue_df["review_status"] == "needs_review").all(), "review_status must be needs_review!"

    column_order = [
        "queue_id",
        "review_priority_tier",
        "review_status",
        "human_review_label",
        "verification_source",
        "reviewer_notes",
        "matched_osm_id",
        "corridor_zone_id",
        "corridor_context_label",
        "road_role_category",
        "osm_highway",
        "osm_name",
        "osm_ref",
        "osm_service_subtype",
        "osm_bridge",
        "osm_tunnel",
        "osm_oneway",
        "osm_lanes",
        "osm_maxspeed",
        "osm_access",
        "osm_prior_road_class",
        "osm_prior_label_rule",
        "prior_auto_review_id",
        "prior_auto_review_label",
        "prior_auto_review_confidence",
        "prior_auto_review_status",
        "trajectory_id",
        "observed_trajectories",
        "n_trajectories",
        "stream",
        "gps_week",
        "gps_tow_sec",
        "epoch_idx_in_traj",
        "is_1hz_anchor",
        "precision_epoch_count_10hz",
        "precision_anchor_count_1hz",
        "prec_lat_deg",
        "prec_lon_deg",
        "prec_sog_mps",
        "prec_cog_deg",
        "prec_ehpe_m",
        "prec_snap_dist_m",
        "prec_conf_score",
        "prec_ambiguity_m",
        "ref_prior_road_class_at_epoch",
        "flag_any_ref_prec_disagreement_on_road",
        "road_centroid_lat",
        "road_centroid_lon",
        "road_length_m",
        "nearby_roads_within_75m",
        "osm_way_url",
        "osm_map_url",
        "aerial_imagery_reference",
        "road_geometry_wkt",
    ]
    queue_df = queue_df[column_order]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    queue_df.to_csv(output_csv, index=False)

    report_text = build_validation_report(queue_df, all_roads_df, output_csv, traj_labels_csv, roads_geojson)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")

    print(f"Saved human-review queue ({len(queue_df)} unique road IDs) -> {output_csv}")
    print(f"Saved validation report -> {report_path}")


def build_validation_report(
    queue_df: pd.DataFrame,
    all_roads_df: pd.DataFrame,
    output_csv: Path,
    traj_labels_csv: Path,
    roads_geojson: Path,
) -> str:
    """Generate the Section 7 data-quality & validation report."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    n_total = len(queue_df)
    n_unique_osm = int(queue_df["matched_osm_id"].nunique())
    n_unique_corridors = int(queue_df["corridor_zone_id"].nunique())
    dup_osm_count = n_total - n_unique_osm

    # Human label counts (strictly unreviewed on generation)
    n_unreviewed = int((queue_df["human_review_label"] == "").sum())
    n_human_reviewed = n_total - n_unreviewed

    # OSM prior breakdowns (NOT ground truth)
    prior_counts = queue_df["osm_prior_road_class"].value_counts().to_dict()
    sr_df = queue_df[queue_df["osm_prior_road_class"] == "service_road"]
    off_df = queue_df[(queue_df["osm_prior_road_class"] == "ambiguous") & (queue_df["osm_highway"] == "service")]
    hw_df = queue_df[queue_df["osm_prior_road_class"] == "highway"]
    amb_surface_df = queue_df[(queue_df["osm_prior_road_class"] == "ambiguous") & (queue_df["osm_highway"] != "service")]

    n_sr_corridors = int(sr_df["corridor_zone_id"].nunique())
    n_hw_corridors = int(hw_df["corridor_zone_id"].nunique())
    n_off_corridors = int(off_df["corridor_zone_id"].nunique())

    # Previously seen in unverified auto_review vs new to review
    n_prev_auto = int((queue_df["prior_auto_review_id"] != "").sum())
    n_new_unreviewed = n_total - n_prev_auto

    role_counts = queue_df["road_role_category"].value_counts()
    traj_counts = queue_df.groupby(["trajectory_id", "osm_prior_road_class"]).size().unstack(fill_value=0)

    # Missing metadata audit
    meta_cols_to_check = [
        "osm_name", "osm_ref", "osm_service_subtype", "osm_maxspeed", "osm_lanes",
        "road_geometry_wkt", "nearby_roads_within_75m", "prior_auto_review_id",
    ]

    lines = [
        "# Seattle Human-Review Road-Labeling Queue Validation Report (v1)",
        "",
        f"**Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  ",
        f"**Generated:** {now_utc}  ",
        f"**Review Queue CSV:** `{output_csv.as_posix()}` (`{n_total}` candidate rows)  ",
        f"**Trajectory & Feature Sources:** `{traj_labels_csv.as_posix()}` + `amazon_gnss_features_v2.csv` (`stream=precision`, `is_1hz_anchor=True`)  ",
        f"**OSM Road Network Source:** `{roads_geojson.as_posix()}` (`41,552` features)  ",
        "",
        "> [!CAUTION]",
        "> **Human Labels Are Unverified (`0` of `" + str(n_total) + "` reviewed):** Every row in `seattle_human_review_queue_v1.csv` has a blank `human_review_label` and `review_status = needs_review`. All `osm_prior_road_class` and `prior_auto_review_label` values are preserved strictly for comparison/triage and are **NOT** verified ground truth.",
        "",
        "---",
        "",
        "## 1. Queue Summary & Diversity Audit",
        "",
        "| Metric | Count | Notes |",
        "|---|---:|---|",
        f"| **Total candidate roads in queue** | **{n_total}** | Strictly `1` precision `1 Hz` epoch per unique `matched_osm_id` |",
        f"| **Unique OSM road IDs (`matched_osm_id`)** | **{n_unique_osm}** | Duplicate `matched_osm_id` rows: `{dup_osm_count}` (`PASS`) |",
        f"| **Unique corridor zones (`1.5 km` UTM Zone 10N)** | **{n_unique_corridors}** | Prevents single-linkage chaining across Seattle highways |",
        f"| **Human-verified rows (`human_review_label` filled)** | **{n_human_reviewed}** | Unreviewed (`blank` + `needs_review`): **{n_unreviewed}** |",
        f"| Candidates with prior unverified `auto_review_label` | {n_prev_auto} | Preserved strictly in `prior_auto_review_label` |",
        f"| New candidates without prior auto-review | {n_new_unreviewed} | Expands coverage beyond the 200-row sample |",
        "",
        "### Candidate Composition by OSM Prior & Role (`NOT` Human Ground Truth)",
        "",
        "| Bucket | Count | Distinct `matched_osm_id` | Distinct `1.5 km` Corridor Zones | Availability Note |",
        "|---|---:|---:|---:|---|",
        f"| `osm_prior_road_class = highway` | {prior_counts.get('highway', 0)} | {len(hw_df)} | {n_hw_corridors} | `motorway` mainline + `motorway_link` ramps (of `{int((all_roads_df['osm_prior_road_class']=='highway').sum())}` total in precision trajectories) |",
        f"| `osm_prior_road_class = service_road` | {prior_counts.get('service_road', 0)} | {len(sr_df)} | **{n_sr_corridors}** | **100% of all `service_road`-prior OSM IDs** in precision trajectories (`unspecified` + `alley`) |",
        f"| Off-street `highway=service` (`ambiguous` prior) | {len(off_df)} | {len(off_df)} | {n_off_corridors} | **100% of precision `driveway`/`parking_aisle`** segments kept separate for audit |",
        f"| Surface / connector `ambiguous` (excl. `service`) | {len(amb_surface_df)} | {len(amb_surface_df)} | {int(amb_surface_df['corridor_zone_id'].nunique())} | Includes `primary_link`, prior `auto=service_road` conflicts (`770771941`, `1259143188`), and disagreements |",
        f"| *Candidate excluded (`human_review_label=excluded`)* | *0* | *0* | *0* | Populated only during human verification |",
        "",
        "### Breakdown by Structural Role (`road_role_category`)",
        "",
        "| `road_role_category` | Candidate Roads |",
        "|---|---:|",
    ]
    for role, cnt in role_counts.items():
        lines.append(f"| `{role}` | {cnt} |")

    lines.extend([
        "",
        "### Trajectory Distribution (Representative Precision `1 Hz` Anchor per Road)",
        "",
        "| `trajectory_id` | `highway` (prior) | `service_road` (prior) | `ambiguous` (prior) | Total Candidates |",
        "|---|---:|---:|---:|---:|",
    ])
    for tid, row in traj_counts.iterrows():
        c_hw = int(row.get("highway", 0))
        c_sr = int(row.get("service_road", 0))
        c_am = int(row.get("ambiguous", 0))
        lines.append(f"| **{tid}** | {c_hw} | {c_sr} | {c_am} | {c_hw + c_sr + c_am} |")

    lines.extend([
        "",
        "### `service_road`-Prior Corridor Distribution (`26` Unique Roads Across `" + str(n_sr_corridors) + "` Corridor Zones)",
        "",
        "| `corridor_zone_id` | Road Count | OSM Road IDs | Role Subtypes |",
        "|---|---:|---|---|",
    ])
    for zid, grp in sr_df.groupby("corridor_zone_id", sort=True):
        ids_str = ", ".join(grp["matched_osm_id"].astype(str).tolist())
        roles_str = ", ".join(sorted(grp["road_role_category"].unique().tolist()))
        lines.append(f"| `{zid}` | {len(grp)} | `{ids_str}` | `{roles_str}` |")

    lines.extend([
        "",
        "### Missing Metadata Counts Across Queue (`" + str(n_total) + "` Rows)",
        "",
        "| Metadata Field | Blank / Missing Count | Notes |",
        "|---|---:|---|",
    ])
    for col in meta_cols_to_check:
        na_cnt = int((queue_df[col].isna() | (queue_df[col].astype(str).str.strip() == "")).sum())
        lines.append(f"| `{col}` | {na_cnt} | Genuine OSM absence (not fabricated) |")

    lines.extend([
        "",
        "---",
        "",
        "## 2. Human-Review Instructions & Allowed Labels",
        "",
        "Enter decisions strictly in `human_review_label` (keep `auto_review_label` and `osm_prior_road_class` untouched):",
        "",
        "| `human_review_label` | Meaning |",
        "|---|---|",
        "| `highway` | Main highway carriageway (controlled-access freeway mainline or dedicated freeway interchange ramp) |",
        "| `service_road` | Road providing local access or service alongside a main road (through-capable frontage road or public access alley) |",
        "| `ambiguous` | Cannot confidently determine road category (surface arterial/street, driveway, parking aisle, tunnel lid, tree occlusion, or unresolved GNSS scatter) |",
        "| `excluded` | Invalid, irrelevant, or unsuitable candidate (e.g., severe GNSS mismatch onto wrong facility such as high-speed `~25 m/s` freeway vehicle snapped to Park & Ride service road) |",
        "",
        "### Workflow Steps",
        "1. Open a working copy of `data/labels/seattle/seattle_human_review_queue_v1.csv` (or load it into QGIS as `EPSG:4326` points using `prec_lon_deg` as `X` and `prec_lat_deg` as `Y`, alongside `data/labels/seattle/seattle_roads_labeled_v2.geojson` for geometry context).",
        "2. Inspect priority **`P1_service_road_candidate`** and **`P2_offstreet_service_or_auto_service_check`** rows first using independent aerial/orthophoto imagery, street-level imagery where available, `osm_way_url`, `osm_map_url`, `prec_sog_mps`, `prec_cog_deg`, and `nearby_roads_within_75m`.",
        "3. Pay special attention to Green Lake / I-5 rows (`958306658`, `958306660`, `958306669`, `958306670`) where `prec_sog_mps` is `~24–25 m/s` next to I-5—verify whether the GNSS epoch occurred on I-5 vs. the service bay (mark `excluded` or `ambiguous` if mismatched).",
        "4. Record your label in `human_review_label`, document the source in `verification_source`, add concise justification in `reviewer_notes`, and update `review_status` to `reviewed`.",
        "",
        "---",
        "",
        "## 3. Data Gap & Future Leakage-Resistant Evaluation Readiness",
        "",
        f"- **Objective Fleet Limitation (Not Fabricated):** Across all `306,214` precision epochs of the 4 existing Seattle trajectories, map-matching touched only **`{len(sr_df)}`** `service_road`-prior OSM IDs across **`{n_sr_corridors}`** `1.5 km` UTM zones and **`{len(off_df)}`** off-street `highway=service` (`driveway`/`parking_aisle`) IDs across **`{n_off_corridors}`** zones. If human verification rejects GPS-drifted/alley candidates (e.g., high-speed I-5 mismatches or parking-aisle driveways), new multi-corridor driving data on true frontage roads will still be needed to scale minority coverage further.",
        "- **Leakage-Resistant Split Key:** Preserve `matched_osm_id` and `corridor_zone_id` exclusively for grouped splitting (`train` and `test` must share zero `matched_osm_id`s and ideally zero `corridor_zone_id`s), never as classifier inputs. Exclude coordinates, reference categories, HMM predictions, and `prior_auto_review_label` from `X`.",
    ])

    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Seattle human-review road-labeling queue (v1).")
    parser.add_argument("--traj-labels-csv", type=Path, default=DEFAULT_TRAJ_LABELS_CSV)
    parser.add_argument("--features-v2-csv", type=Path, default=DEFAULT_FEATURES_V2_CSV)
    parser.add_argument("--auto-review-csv", type=Path, default=DEFAULT_AUTO_REVIEW_CSV)
    parser.add_argument("--roads-geojson", type=Path, default=DEFAULT_ROADS_GEOJSON)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    build_human_review_queue(
        traj_labels_csv=args.traj_labels_csv,
        features_v2_csv=args.features_v2_csv,
        auto_review_csv=args.auto_review_csv,
        roads_geojson=args.roads_geojson,
        output_csv=args.output_csv,
        report_path=args.report_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
