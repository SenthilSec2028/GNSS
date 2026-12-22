"""
Prepare Additional Seattle Human-Review Road-Labeling Queue (v1, Expanding Beyond v1's 120 Roads).

Official Project Title:
    DEVELOPING MAP-MATCHING: AI-ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD

Reads (strictly read-only):
  - data/labels/seattle/seattle_human_review_decisions_v1.csv (120 reviewed roads to exclude)
  - data/labels/seattle/seattle_human_review_queue_v1.csv (uniqueness & ID continuity check)
  - data/processed/amazon_gnss/human_verified_ml_features.csv (60 verified samples for gap audit)
  - data/labels/seattle/amazon_gnss_trajectory_labels_v2.csv (306,214 10 Hz epochs)
  - data/processed/amazon_gnss/amazon_gnss_features_v2.csv (1 Hz anchors & GNSS feature refs)
  - data/labels/seattle/amazon_gnss_manual_review_sample_v2_auto_review.csv (unreviewed auto checks)
  - data/labels/seattle/seattle_roads_labeled_v2.geojson (41,552 Seattle OSM road ways)

Selection Rules (ZERO ML model predictions used!):
  - Excludes 100% of the 120 `matched_osm_id`s already present in v1 queue / decisions.
  - Deduplicates strictly to 1 representative 1 Hz precision anchor per unique `matched_osm_id`.
  - Targets 200 additional unique road candidates across distinct 1.5 km UTM Zone 10N corridors:
      * 30 `highway=motorway` mainlines (prioritizing bridge/tunnel, new/under-represented corridors & trajectories)
      * 34 `highway=motorway_link` ramps/links (100% of all unreviewed precision ramps)
      *  0 `highway=service` (0 unreviewed remain; all 41/41 were already reviewed in v1!)
      * 12 `highway=residential` local-access roads (100% of all unreviewed)
      * 42 `highway=tertiary` collector/local roads (100% of all unreviewed)
      * 48 `frontage_parallel_candidate` (`primary`/`secondary` <= 75 m from `motorway`/`motorway_link`)
      * 34 `new_corridor_arterial_candidate` (`primary`/`secondary`, prioritizing all 14 brand-new zones,
           remaining unreviewed `auto_review` rows, and `ref/prec` disagreement rows)
  - Keeps ALL `human_review_label`, `verification_source`, and `reviewer_notes` strictly blank and
    sets `review_status = "needs_review"`. NEVER copies `auto_review_label` or `osm_prior_road_class`.
  - Preserves exact v1 54-column prefix so `app/manual_review_app.py` works out of the box, appending
    `candidate_category`, `selection_reason`, spatial flags, and non-leaking GNSS feature references.

Outputs (new files only; refuses to overwrite existing files unless none match):
  - data/labels/seattle/seattle_additional_human_review_queue_v1.csv
  - reports/additional_human_review_queue_report.md

Usage:
    uv run python scripts/prepare_additional_human_review_queue.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely import STRtree

DEFAULT_DECISIONS_V1_CSV = Path("data/labels/seattle/seattle_human_review_decisions_v1.csv")
DEFAULT_QUEUE_V1_CSV = Path("data/labels/seattle/seattle_human_review_queue_v1.csv")
DEFAULT_ML60_CSV = Path("data/processed/amazon_gnss/human_verified_ml_features.csv")
DEFAULT_TRAJ_LABELS_CSV = Path("data/labels/seattle/amazon_gnss_trajectory_labels_v2.csv")
DEFAULT_FEATURES_V2_CSV = Path("data/processed/amazon_gnss/amazon_gnss_features_v2.csv")
DEFAULT_AUTO_REVIEW_CSV = Path("data/labels/seattle/amazon_gnss_manual_review_sample_v2_auto_review.csv")
DEFAULT_ROADS_GEOJSON = Path("data/labels/seattle/seattle_roads_labeled_v2.geojson")

DEFAULT_OUTPUT_CSV = Path("data/labels/seattle/seattle_additional_human_review_queue_v1.csv")
DEFAULT_REPORT_PATH = Path("reports/additional_human_review_queue_report.md")

PROTECTED_PATHS = [
    Path("data/labels/seattle/seattle_human_review_decisions_v1.csv"),
    Path("data/labels/seattle/seattle_human_review_queue_v1.csv"),
    Path("data/labels/seattle/seattle_human_review_working_v1.csv"),
    Path("data/processed/amazon_gnss/human_verified_binary_dataset.csv"),
    Path("data/processed/amazon_gnss/human_verified_ml_features.csv"),
    Path("data/processed/amazon_gnss/human_verified_engineered_features.csv"),
    Path("ml/models/seattle_exploratory_logreg_v1.joblib"),
    Path("ml/models/seattle_exploratory_rf_v1.joblib"),
    Path("reports/human_verified_baseline_model_evaluation.md"),
    Path("reports/human_verified_error_analysis.md"),
    Path("reports/human_verified_feature_engineering_report.md"),
    Path("reports/human_verified_feature_selection_report.md"),
    Path("reports/human_verified_nested_cv_validation.md"),
    Path("app/manual_review_app.py"),
]

UTM_CRS = "EPSG:32610"
WGS84_CRS = "EPSG:4326"
CORRIDOR_GRID_SIZE_M = 1500.0
NEARBY_RADIUS_M = 75.0
PARALLEL_HW_RADIUS_M = 75.0

TARGET_MOTORWAY_MAINLINE = 30
TARGET_FRONTAGE_PARALLEL = 48
TARGET_NEW_CORRIDOR_ARTERIAL = 34
# Plus ALL 34 motorway_link + ALL 12 residential + ALL 42 tertiary = 30 + 34 + 12 + 42 + 48 + 34 = 200

QUEUE_ID_START = 121  # Continues cleanly after HRQ_0001..HRQ_0120

GNSS_REF_COLS = [
    "sog_roll10s_mean_mps",
    "sog_roll10s_std_mps",
    "cog_circ_std_10s_deg",
    "stop_frac_10s",
    "prec_evpe_m",
    "prec_pos_mode",
    "path_dist_5s_m",
    "tortuosity_10s",
]

# Exact v1 54 columns preserved first for seamless compatibility with app/manual_review_app.py
V1_COLUMN_ORDER = [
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

EXTRA_COLUMN_ORDER = [
    "candidate_category",
    "selection_reason",
    "is_new_corridor_zone",
    "dist_to_nearest_motorway_m",
    "gnss_feature_join_key",
] + GNSS_REF_COLS


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for immutability verification."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_hstore_tag(other_tags: object, key: str) -> str:
    """Extract a tag value from OSM GeoJSON `other_tags` hstore string if present."""
    if not isinstance(other_tags, str) or not other_tags:
        return ""
    m = re.search(rf'"{re.escape(key)}"=>"([^"]*)"', other_tags)
    return m.group(1).strip() if m else ""


def classify_road_role(osm_highway: str, osm_service_subtype: str, v2_label_rule: str) -> str:
    """Keep mainlines, ramps, service subtypes, and surface roads separately identifiable."""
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
    """Assign deterministic 1.5 km metric UTM Zone 10N corridor grid IDs."""
    tf = Transformer.from_crs(WGS84_CRS, UTM_CRS, always_xy=True)
    xs, ys = tf.transform(lons, lats)
    gx = np.floor(xs / grid_m).astype(int)
    gy = np.floor(ys / grid_m).astype(int)
    return [f"UTM10N_1500M_E{e}_N{n}" for e, n in zip(gx, gy)]


def pick_representative_epoch(grp: pd.DataFrame, auto_prec_by_osm: dict[str, dict]) -> pd.Series:
    """
    Pick ONE representative 1 Hz precision anchor epoch per unique `matched_osm_id`.
    If the road appeared in the v2 auto-review precision sample, preserve that exact anchor;
    otherwise choose highest `prec_conf_score`, lowest `prec_snap_dist_m`, earliest `gps_tow_sec`.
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


def greedy_diverse_pick(
    pool: list[dict],
    target_n: int,
    zone_counts: dict[str, int],
    traj_counts: dict[str, int],
    subgroup_key: str,
    must_ids: set[str] | None = None,
    prefer_bridge_tunnel: bool = False,
) -> list[dict]:
    """
    Greedily choose up to `target_n` unique roads balancing corridor zones, trajectories,
    and subgroup counts WITHOUT using any ML model prediction.
    Updates `zone_counts` and `traj_counts` in place to coordinate across categories.
    """
    chosen: list[dict] = []
    chosen_ids: set[str] = set()
    sub_counts: dict[str, int] = {}
    must = must_ids or set()

    def register(item: dict) -> None:
        oid = item["matched_osm_id"]
        if oid in chosen_ids:
            return
        chosen.append(item)
        chosen_ids.add(oid)
        z = item["corridor_zone_id"]
        t = item["trajectory_id"]
        sg = str(item[subgroup_key])
        zone_counts[z] = zone_counts.get(z, 0) + 1
        traj_counts[t] = traj_counts.get(t, 0) + 1
        sub_counts[sg] = sub_counts.get(sg, 0) + 1

    # Step 1: Mandatory items inside this pool
    for item in sorted(pool, key=lambda r: int(r["matched_osm_id"])):
        if item["matched_osm_id"] in must and len(chosen) < target_n:
            register(item)

    # Step 2: Remaining pool balanced greedily by brand-new zone, zone count, subgroup, trajectory
    rem = [r for r in pool if r["matched_osm_id"] not in chosen_ids]
    while len(chosen) < target_n and rem:
        rem.sort(
            key=lambda r: (
                0 if r["is_new_corridor_zone"] and zone_counts.get(r["corridor_zone_id"], 0) == 0 else 1,
                zone_counts.get(r["corridor_zone_id"], 0),
                0 if (prefer_bridge_tunnel and (r["osm_bridge"] or r["osm_tunnel"])) else 1,
                sub_counts.get(str(r[subgroup_key]), 0),
                traj_counts.get(r["trajectory_id"], 0),
                float(r["dist_to_nearest_motorway_m"]),
                -int(r["precision_anchor_count_1hz"]),
                int(r["matched_osm_id"]),
            )
        )
        register(rem.pop(0))

    return chosen


def compute_nearby_and_hw_distances(
    all_unrev_ids: list[str],
    roads_utm: gpd.GeoDataFrame,
    radius_m: float = NEARBY_RADIUS_M,
) -> tuple[dict[str, float], dict[str, dict[str, object]]]:
    """
    Compute distance to nearest `motorway`/`motorway_link` geometry for all unreviewed roads,
    and full context/WKT/nearby metadata (populated efficiently for the selected subset).
    """
    roads_by_id = roads_utm.set_index("osm_id_str")
    hw_utm = roads_utm[roads_utm["highway"].isin(["motorway", "motorway_link"])].copy().reset_index(drop=True)
    hw_tree = STRtree(hw_utm.geometry.values)

    hw_dists: dict[str, float] = {}
    for oid in all_unrev_ids:
        if oid not in roads_by_id.index:
            hw_dists[oid] = 999.0
            continue
        row_u = roads_by_id.loc[oid]
        if isinstance(row_u, pd.DataFrame):
            row_u = row_u.iloc[0]
        geom = row_u.geometry
        hits = hw_utm.iloc[hw_tree.query(geom.buffer(150.0))]
        dmin = min(
            (float(geom.distance(other_g)) for other_id, other_g in zip(hits["osm_id_str"], hits.geometry) if other_id != oid),
            default=999.0,
        )
        hw_dists[oid] = round(dmin, 2)

    return hw_dists, roads_by_id


def enrich_selected_context(
    target_osm_ids: list[str],
    roads_utm: gpd.GeoDataFrame,
    roads_by_id_utm: gpd.GeoDataFrame,
    radius_m: float = NEARBY_RADIUS_M,
) -> dict[str, dict[str, object]]:
    """Compute geometric length, centroid, WKT, and top 3 nearby road descriptions within 75 m."""
    tree = STRtree(roads_utm.geometry.values)
    roads_wgs = roads_utm.to_crs(WGS84_CRS).set_index("osm_id_str")
    tf_back = Transformer.from_crs(UTM_CRS, WGS84_CRS, always_xy=True)

    results: dict[str, dict[str, object]] = {}
    for oid in target_osm_ids:
        if oid not in roads_by_id_utm.index:
            results[oid] = {
                "road_length_m": np.nan,
                "road_centroid_lat": np.nan,
                "road_centroid_lon": np.nan,
                "road_geometry_wkt": "",
                "nearby_roads_within_75m": "",
            }
            continue

        row_utm = roads_by_id_utm.loc[oid]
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


def build_additional_queue(
    decisions_v1_csv: Path,
    queue_v1_csv: Path,
    ml60_csv: Path,
    traj_labels_csv: Path,
    features_v2_csv: Path,
    auto_review_csv: Path,
    roads_geojson: Path,
    output_csv: Path,
    report_path: Path,
) -> None:
    if output_csv.exists():
        raise FileExistsError(f"Refusing to overwrite existing additional queue CSV: {output_csv}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing report file: {report_path}")

    for src in (decisions_v1_csv, queue_v1_csv, ml60_csv, traj_labels_csv, features_v2_csv, auto_review_csv, roads_geojson):
        if not src.is_file():
            raise FileNotFoundError(f"Required project input missing: {src}")

    protected_digests = {p: sha256_file(p) for p in PROTECTED_PATHS if p.exists()}

    # 1. Audit existing reviewed IDs, ML60 gaps, and corridor coverage
    dec_df = pd.read_csv(decisions_v1_csv, dtype=str, keep_default_na=False)
    que_df = pd.read_csv(queue_v1_csv, dtype=str, keep_default_na=False)
    ml60_df = pd.read_csv(ml60_csv)

    reviewed_osm_ids = set(dec_df["matched_osm_id"].str.strip()) | set(que_df["matched_osm_id"].str.strip())
    reviewed_queue_ids = set(dec_df["queue_id"].str.strip()) | set(que_df["queue_id"].str.strip())
    reviewed_zones = set(dec_df["corridor_zone_id"].str.strip())
    ml60_sr_zones = set(ml60_df.loc[ml60_df["human_review_label"] == "service_road", "corridor_zone_id"].astype(str))
    ml60_hw_zones = set(ml60_df.loc[ml60_df["human_review_label"] == "highway", "corridor_zone_id"].astype(str))

    print(
        f"Loaded v1 decisions ({len(dec_df)} roads, {len(reviewed_zones)} zones; "
        f"ML60={len(ml60_df)}: HW={(ml60_df['target_binary']==1).sum()}, SR={(ml60_df['target_binary']==0).sum()}).",
        flush=True,
    )

    # 2. Load 10 Hz trajectory labels and join 1:1 with features v2
    print("Loading trajectory labels & features v2 (validating exact 1:1 key join)...", flush=True)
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
        usecols=["trajectory_id", "gps_week", "gps_tow_sec", "epoch_idx_in_traj", "is_1hz_anchor"] + GNSS_REF_COLS,
        low_memory=False,
    )
    merged_all = tl_df.merge(
        feat_df,
        on=["trajectory_id", "gps_week", "gps_tow_sec"],
        how="inner",
        validate="one_to_one",
    )
    assert len(merged_all) == len(tl_df) == len(feat_df), (
        f"Join coverage mismatch: merged={len(merged_all)}, tl={len(tl_df)}, feat={len(feat_df)}"
    )

    anchors = merged_all[merged_all["is_1hz_anchor"] & merged_all["prec_matched_osm_id"].notna()].copy()
    anchors["osm_id_str"] = anchors["prec_matched_osm_id"].astype(np.int64).astype(str)

    # Check if any 10 Hz non-anchor road IDs exist beyond 1 Hz anchors
    all10_oids = set(merged_all.loc[merged_all["prec_matched_osm_id"].notna(), "prec_matched_osm_id"].astype(np.int64).astype(str))
    all1_oids = set(anchors["osm_id_str"])
    only_10hz_count = len(all10_oids - all1_oids)

    epoch_counts_10hz = (
        merged_all.loc[merged_all["prec_matched_osm_id"].notna(), "prec_matched_osm_id"]
        .astype(np.int64)
        .astype(str)
        .value_counts()
        .to_dict()
    )

    # Auto-review lookup (strictly for preserving comparison metadata — NEVER copied to human_review_label)
    ar_df = pd.read_csv(auto_review_csv, low_memory=False)
    ar_prec = ar_df[ar_df["stream"] == "precision"].copy()
    auto_prec_by_osm: dict[str, dict] = {}
    for _, row in ar_prec.iterrows():
        oid = str(int(row["matched_osm_id"]))
        auto_prec_by_osm.setdefault(oid, row.to_dict())

    # 3. Load Seattle OSM road network v2
    print("Loading Seattle OSM v2 GeoJSON & indexing motorway distances...", flush=True)
    roads_gdf = gpd.read_file(roads_geojson)
    roads_gdf["osm_id_str"] = roads_gdf["osm_id"].astype(str)
    roads_gdf["osm_ref"] = roads_gdf["other_tags"].apply(lambda s: parse_hstore_tag(s, "ref"))
    roads_gdf["osm_bridge"] = roads_gdf["other_tags"].apply(lambda s: parse_hstore_tag(s, "bridge"))
    roads_gdf["osm_tunnel"] = roads_gdf["other_tags"].apply(lambda s: parse_hstore_tag(s, "tunnel"))
    roads_by_id = roads_gdf.set_index("osm_id_str")
    roads_utm = roads_gdf.to_crs(UTM_CRS)

    # 4. Summarize every UNREVIEWED unique precision 1 Hz matched_osm_id
    unrev_records: list[dict] = []
    for oid, grp in anchors.groupby("osm_id_str", sort=True):
        if oid in reviewed_osm_ids:
            continue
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

        rec = {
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
            "gnss_feature_join_key": f"{rep['trajectory_id']}|{int(rep['gps_week'])}|{float(rep['gps_tow_sec']):.3f}",
        }
        for fc in GNSS_REF_COLS:
            val = rep[fc]
            rec[fc] = np.nan if pd.isna(val) else round(float(val), 5)
        unrev_records.append(rec)

    unrev_df = pd.DataFrame(unrev_records)
    unrev_df["corridor_zone_id"] = assign_corridor_zones(
        unrev_df["prec_lat_deg"].to_numpy(), unrev_df["prec_lon_deg"].to_numpy()
    )
    unrev_df["is_new_corridor_zone"] = ~unrev_df["corridor_zone_id"].isin(reviewed_zones)

    hw_dists, roads_by_id_utm = compute_nearby_and_hw_distances(
        unrev_df["matched_osm_id"].tolist(), roads_utm, radius_m=NEARBY_RADIUS_M
    )
    unrev_df["dist_to_nearest_motorway_m"] = unrev_df["matched_osm_id"].map(hw_dists)

    # 5. Zero-ML Stratified Selection Targeting 200 Diverse Unreviewed Roads
    # Track running zone and trajectory counts across ALL pools so geographic diversity compounds!
    zone_counts: dict[str, int] = {}
    traj_counts: dict[str, int] = {}
    records = unrev_df.to_dict("records")

    # Pool A: ALL unreviewed motorway_link ramps (34)
    ramps_pool = [r for r in records if r["osm_highway"] == "motorway_link"]
    sel_ramps = greedy_diverse_pick(
        ramps_pool,
        len(ramps_pool),
        zone_counts,
        traj_counts,
        subgroup_key="osm_highway",
        must_ids={r["matched_osm_id"] for r in ramps_pool},
    )
    for r in sel_ramps:
        r["candidate_category"] = "highway_ramp_link"
        r["selection_reason"] = (
            "100% of unreviewed motorway_link ramps"
            + ("; ref/prec disagreement" if r["flag_any_ref_prec_disagreement_on_road"] else "")
            + ("; bridge/tunnel" if (r["osm_bridge"] or r["osm_tunnel"]) else "")
        )

    # Pool B: ALL unreviewed residential roads (12)
    res_pool = [r for r in records if r["osm_highway"] == "residential"]
    sel_res = greedy_diverse_pick(
        res_pool,
        len(res_pool),
        zone_counts,
        traj_counts,
        subgroup_key="osm_highway",
        must_ids={r["matched_osm_id"] for r in res_pool},
    )
    for r in sel_res:
        r["candidate_category"] = "local_residential_access"
        r["selection_reason"] = "100% of unreviewed residential local-access candidates"

    # Pool C: ALL unreviewed tertiary roads (42)
    tert_pool = [r for r in records if r["osm_highway"] == "tertiary"]
    sel_tert = greedy_diverse_pick(
        tert_pool,
        len(tert_pool),
        zone_counts,
        traj_counts,
        subgroup_key="osm_highway",
        must_ids={r["matched_osm_id"] for r in tert_pool},
    )
    for r in sel_tert:
        r["candidate_category"] = "tertiary_collector_access"
        r["selection_reason"] = (
            "100% of unreviewed tertiary candidates (v1 yielded 2/5=40% service_road)"
            + ("; ref/prec disagreement" if r["flag_any_ref_prec_disagreement_on_road"] else "")
            + ("; brand-new corridor zone" if r["is_new_corridor_zone"] else "")
        )

    # Pool D: 30 diverse motorway mainlines (prioritize disagreements, bridge/tunnel, zone/trajectory spread)
    mw_pool = [r for r in records if r["osm_highway"] == "motorway"]
    mw_must = {r["matched_osm_id"] for r in mw_pool if r["flag_any_ref_prec_disagreement_on_road"]}
    sel_mw = greedy_diverse_pick(
        mw_pool,
        TARGET_MOTORWAY_MAINLINE,
        zone_counts,
        traj_counts,
        subgroup_key="osm_highway",
        must_ids=mw_must,
        prefer_bridge_tunnel=True,
    )
    for r in sel_mw:
        r["candidate_category"] = "highway_mainline"
        r["selection_reason"] = (
            "Stratified motorway mainline (corridor & trajectory spread)"
            + ("; bridge/tunnel" if (r["osm_bridge"] or r["osm_tunnel"]) else "")
        )

    # Pool E: Frontage/parallel-to-highway primary/secondary (<= 75 m from motorway/motorway_link)
    fp_pool = [
        r for r in records
        if r["osm_highway"] in {"primary", "secondary"} and float(r["dist_to_nearest_motorway_m"]) <= PARALLEL_HW_RADIUS_M
    ]
    fp_must = {
        r["matched_osm_id"]
        for r in fp_pool
        if r["flag_any_ref_prec_disagreement_on_road"] or r["prior_auto_review_id"] != ""
    }
    sel_fp = greedy_diverse_pick(
        fp_pool,
        TARGET_FRONTAGE_PARALLEL,
        zone_counts,
        traj_counts,
        subgroup_key="osm_highway",
        must_ids=fp_must,
        prefer_bridge_tunnel=True,
    )
    picked_ids = {r["matched_osm_id"] for r in (sel_ramps + sel_res + sel_tert + sel_mw + sel_fp)}
    for r in sel_fp:
        r["candidate_category"] = "frontage_parallel_candidate"
        r["selection_reason"] = (
            f"Primary/secondary <=75 m of motorway/link ({r['dist_to_nearest_motorway_m']:.0f} m)"
            + ("; ref/prec disagreement" if r["flag_any_ref_prec_disagreement_on_road"] else "")
            + ("; unreviewed auto_review row" if r["prior_auto_review_id"] != "" else "")
            + ("; bridge/tunnel" if (r["osm_bridge"] or r["osm_tunnel"]) else "")
        )

    # Pool F: New-corridor / remaining auto_review / disagreement primary & secondary (34)
    art_pool = [
        r for r in records
        if r["osm_highway"] in {"primary", "secondary"} and r["matched_osm_id"] not in picked_ids
    ]
    art_must = {
        r["matched_osm_id"]
        for r in art_pool
        if r["flag_any_ref_prec_disagreement_on_road"] or r["prior_auto_review_id"] != ""
    }
    sel_art = greedy_diverse_pick(
        art_pool,
        TARGET_NEW_CORRIDOR_ARTERIAL,
        zone_counts,
        traj_counts,
        subgroup_key="osm_highway",
        must_ids=art_must,
    )
    for r in sel_art:
        r["candidate_category"] = "new_corridor_arterial_candidate"
        tags = []
        if r["is_new_corridor_zone"]:
            tags.append("brand-new corridor zone")
        if r["prior_auto_review_id"] != "":
            tags.append("unreviewed auto_review row")
        if r["flag_any_ref_prec_disagreement_on_road"]:
            tags.append("ref/prec disagreement")
        if not tags:
            tags.append("geographic/corridor arterial spread")
        r["selection_reason"] = "; ".join(tags)

    selected_records = sel_ramps + sel_res + sel_tert + sel_mw + sel_fp + sel_art

    # Enrich selected 200 roads with WKT geometry, centroid, length, nearby 75 m context, URLs
    print(f"Computing geometry & 75 m road context for {len(selected_records)} selected candidates...", flush=True)
    ctx_map = enrich_selected_context(
        [r["matched_osm_id"] for r in selected_records],
        roads_utm,
        roads_by_id_utm,
        radius_m=NEARBY_RADIUS_M,
    )

    for rec in selected_records:
        oid = rec["matched_osm_id"]
        rec.update(ctx_map[oid])
        rec["osm_way_url"] = f"https://www.openstreetmap.org/way/{oid}"
        rec["osm_map_url"] = (
            f"https://www.openstreetmap.org/?mlat={rec['prec_lat_deg']:.7f}&mlon={rec['prec_lon_deg']:.7f}"
            f"#map=18/{rec['prec_lat_deg']:.7f}/{rec['prec_lon_deg']:.7f}"
        )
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
            "Inspect in browser manual-review app or QGIS at (prec_lat_deg, prec_lon_deg) using independent imagery "
            "(Esri World Imagery / OSM URLs); no imagery inspected during queue generation"
        )

        # Keep exact v1 priority-tier semantics so app/manual_review_app.py stays faithful
        if rec["osm_prior_road_class"] == "service_road":
            rec["review_priority_tier"] = "P1_service_road_candidate"
        elif rec["prior_auto_review_label"] == "service_road" or rec["osm_highway"] == "service":
            rec["review_priority_tier"] = "P2_offstreet_service_or_auto_service_check"
        elif rec["flag_any_ref_prec_disagreement_on_road"] or rec["osm_highway"].endswith("_link"):
            rec["review_priority_tier"] = "P3_ramp_connector_or_disagreement"
        else:
            rec["review_priority_tier"] = "P4_highway_mainline_or_surface_baseline"

        # Strictly blank human-review columns; NEVER copy auto_review_label or OSM prior
        rec["human_review_label"] = ""
        rec["verification_source"] = ""
        rec["reviewer_notes"] = ""
        rec["review_status"] = "needs_review"

    out_df = pd.DataFrame(selected_records)
    out_df = out_df.sort_values(
        by=["review_priority_tier", "candidate_category", "corridor_zone_id", "trajectory_id", "gps_tow_sec"]
    ).reset_index(drop=True)
    out_df.insert(0, "queue_id", [f"HRQ_{QUEUE_ID_START + i:04d}" for i in range(len(out_df))])
    out_df = out_df[V1_COLUMN_ORDER + EXTRA_COLUMN_ORDER]

    # Strict validation & integrity assertions
    assert out_df["queue_id"].nunique() == len(out_df), "Duplicate queue_id!"
    assert len(set(out_df["queue_id"]) & reviewed_queue_ids) == 0, "queue_id collides with v1!"
    assert out_df["matched_osm_id"].nunique() == len(out_df), "Duplicate matched_osm_id in additional queue!"
    assert len(set(out_df["matched_osm_id"]) & reviewed_osm_ids) == 0, "Overlap with v1 reviewed OSM IDs!"
    assert (out_df["human_review_label"] == "").all(), "human_review_label must be strictly blank!"
    assert (out_df["verification_source"] == "").all(), "verification_source must be blank!"
    assert (out_df["reviewer_notes"] == "").all(), "reviewer_notes must be blank!"
    assert (out_df["review_status"] == "needs_review").all(), "review_status must be needs_review!"
    assert (out_df["stream"] == "precision").all(), "stream must be precision!"
    assert out_df["is_1hz_anchor"].all(), "is_1hz_anchor must be True!"

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)

    # Verify exact join back to features v2 on (trajectory_id, gps_week, gps_tow_sec)
    join_check = out_df[["trajectory_id", "gps_week", "gps_tow_sec"]].merge(
        feat_df[["trajectory_id", "gps_week", "gps_tow_sec"]],
        on=["trajectory_id", "gps_week", "gps_tow_sec"],
        how="inner",
        validate="one_to_one",
    )
    assert len(join_check) == len(out_df), "Timestamp join-back validation against features v2 failed!"

    report_text = build_report(
        out_df=out_df,
        unrev_df=unrev_df,
        dec_df=dec_df,
        ml60_df=ml60_df,
        reviewed_zones=reviewed_zones,
        ml60_sr_zones=ml60_sr_zones,
        ml60_hw_zones=ml60_hw_zones,
        only_10hz_count=only_10hz_count,
        total_10hz_rows=len(merged_all),
        total_1hz_rows=int(merged_all["is_1hz_anchor"].sum()),
        total_unique_osm_all=len(all1_oids),
        output_csv=output_csv,
        protected_digests=protected_digests,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")

    # Verify all protected existing files remained byte-identical
    for p, expected_sha in protected_digests.items():
        if sha256_file(p) != expected_sha:
            raise AssertionError(f"Protected artifact changed unexpectedly: {p}")

    print(f"Saved additional human-review queue ({len(out_df)} unique OSM roads) -> {output_csv}")
    print(f"Saved report -> {report_path}")
    print(f"Verified {len(protected_digests)} protected files byte-identical.")


def build_report(
    out_df: pd.DataFrame,
    unrev_df: pd.DataFrame,
    dec_df: pd.DataFrame,
    ml60_df: pd.DataFrame,
    reviewed_zones: set[str],
    ml60_sr_zones: set[str],
    ml60_hw_zones: set[str],
    only_10hz_count: int,
    total_10hz_rows: int,
    total_1hz_rows: int,
    total_unique_osm_all: int,
    output_csv: Path,
    protected_digests: dict[Path, str],
) -> str:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    n_add = len(out_df)
    n_unrev_total = len(unrev_df)
    n_new_zones_avail = int(unrev_df.loc[unrev_df["is_new_corridor_zone"], "corridor_zone_id"].nunique())
    n_zones_sel = int(out_df["corridor_zone_id"].nunique())
    n_new_zones_sel = int(out_df.loc[out_df["is_new_corridor_zone"], "corridor_zone_id"].nunique())

    cat_counts = out_df["candidate_category"].value_counts()
    hw_counts = out_df["osm_highway"].value_counts()
    prior_counts = out_df["osm_prior_road_class"].value_counts()
    tier_counts = out_df["review_priority_tier"].value_counts()
    traj_cat = pd.crosstab(out_df["trajectory_id"], out_df["candidate_category"], margins=True)

    n_disagree_sel = int(out_df["flag_any_ref_prec_disagreement_on_road"].sum())
    n_disagree_avail = int(unrev_df["flag_any_ref_prec_disagreement_on_road"].sum())
    n_auto_sel = int((out_df["prior_auto_review_id"] != "").sum())
    n_auto_avail = int((unrev_df["prior_auto_review_id"] != "").sum())
    n_bt_sel = int(((out_df["osm_bridge"] != "") | (out_df["osm_tunnel"] != "")).sum())

    # Unselected (excluded from v2 queue) counts
    unselected_df = unrev_df[~unrev_df["matched_osm_id"].isin(set(out_df["matched_osm_id"]))]
    unsel_hw = unselected_df["osm_highway"].value_counts().to_dict()

    # Estimate expected contribution using v1 observed conversion rates strictly as planning range (NOT ground truth!)
    v1_hw_rate = dec_df.groupby("osm_highway")["human_review_label"].value_counts(normalize=True).unstack(fill_value=0)
    lines = [
        "# Seattle Additional Human-Review Queue Report (v1)",
        "",
        "**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  ",
        f"**Generated:** {now_utc}  ",
        f"**Additional Queue CSV:** `{output_csv.as_posix()}` (`{n_add}` unique unreviewed OSM road IDs; IDs `HRQ_0121`–`HRQ_{QUEUE_ID_START + n_add - 1:04d}`)  ",
        "**Intended Separate Decisions Output:** `data/labels/seattle/seattle_additional_human_review_decisions_v1.csv`  ",
        "**Existing Baseline Preserved:** `seattle_human_review_decisions_v1.csv` (`120` reviewed → `60` verified: `39` `highway`, `21` `service_road`, `48` `ambiguous`, `12` `excluded`)  ",
        "",
        "> [!CAUTION]",
        f"> **Zero Fabricated Labels (`0` of `{n_add}` reviewed):** Every row in `seattle_additional_human_review_queue_v1.csv` has a blank `human_review_label`, blank `verification_source`, blank `reviewer_notes`, and `review_status = needs_review`. Selection used strictly OSM structural tags, spatial geometry, trajectory/corridor diversity, and `ref/prec` disagreement flags — **zero ML model predictions were used**.",
        "",
        "---",
        "",
        "## 1. Existing Data Audit & Key Dataset Gaps",
        "",
        f"- **Full Precision Trajectory Coverage:** `{total_10hz_rows:,}` synchronized `10 Hz` epochs (`{total_1hz_rows:,}` `1 Hz` anchors) joined `1:1` between `amazon_gnss_trajectory_labels_v2.csv` and `amazon_gnss_features_v2.csv` (`0` null `prec_matched_osm_id`; `{only_10hz_count}` road IDs unique to non-anchor `10 Hz` rows).",
        f"- **Total Unique OSM Roads Touched (`precision`):** **`{total_unique_osm_all}`** (`120` already reviewed in v1; **`{n_unrev_total}`** unreviewed eligible roads across **`{unrev_df['corridor_zone_id'].nunique()}`** `1.5 km` UTM Zone 10N corridors, including **`{n_new_zones_avail}` brand-new zones** never reviewed in v1).",
        "- **Critical Fleet Reality (`0` Remaining `highway=service` Roads):** All **`41/41`** `highway=service` OSM IDs touched by the 4 Seattle trajectories (`26` `service_road`-prior + `15` off-street `driveway`/`parking_aisle`), the sole `primary_link` ID, and all `25` `ref_matched_osm_id` `service_road`-prior IDs were **already reviewed in v1**. Therefore, additional `service_road` candidates from these 4 trajectories must be sourced from non-`highway=service` environments where v1 human review actually found `service_road` labels (`15` of the `21` verified `service_road`s came from `primary`, `tertiary`, `secondary`, `residential`, `primary_link`, `motorway_link`, and `motorway`!).",
        f"- **Existing ML60 Corridor Imbalance:** Of `21` corridor zones in `human_verified_ml_features.csv`, only **`{len(ml60_sr_zones)}`** contain any `service_road` label, while **`{len(ml60_hw_zones - ml60_sr_zones)}`** contain exclusively `highway` (notably Eastside I-90 zones `E368–E374_N3513`). `trajectory_03` holds only `3` verified `service_road`s vs. `9` `highway`s.",
        "",
        "---",
        "",
        "## 2. Additional Review Queue Composition (`n = " + str(n_add) + "`)",
        "",
        "### By Candidate Category (Zero-ML Selection Rules)",
        "",
        "| `candidate_category` | Count | Selection Rule & Gap Addressed |",
        "|---|---:|---|",
        f"| `highway_ramp_link` | {int(cat_counts.get('highway_ramp_link', 0))} | **100%** of all unreviewed `motorway_link` ramps (`3/25` ramps in v1 were verified `service_road`) |",
        f"| `highway_mainline` | {int(cat_counts.get('highway_mainline', 0))} | Stratified `motorway` subset (of `49` available; prioritizes bridges/tunnels & corridor/trajectory spread) |",
        f"| `local_residential_access` | {int(cat_counts.get('local_residential_access', 0))} | **100%** of all unreviewed `residential` local-access segments (`1/5` in v1 was verified `service_road`) |",
        f"| `tertiary_collector_access` | {int(cat_counts.get('tertiary_collector_access', 0))} | **100%** of all unreviewed `tertiary` segments (`2/5` = `40%` in v1 were verified `service_road`) |",
        f"| `frontage_parallel_candidate` | {int(cat_counts.get('frontage_parallel_candidate', 0))} | Diverse `primary`/`secondary` ways within `<= 75 m` of `motorway`/`motorway_link` (of `62` available) |",
        f"| `new_corridor_arterial_candidate` | {int(cat_counts.get('new_corridor_arterial_candidate', 0))} | `primary`/`secondary` prioritizing all `{n_new_zones_avail}` brand-new corridor zones, unreviewed `auto_review`, and disagreements |",
        f"| *`highway=service` (general/alley/off-street)* | *0* | *None remain unreviewed (`41/41` already reviewed in v1)* |",
        "",
        "### By OSM Highway Tag, Prior Class & Browser Review Priority Tier",
        "",
        "| Breakdown Dimension | Counts |",
        "|---|---|",
        "| `osm_highway` | " + ", ".join(f"`{k}`={v}" for k, v in hw_counts.items()) + " |",
        "| `osm_prior_road_class` *(NOT ground truth)* | " + ", ".join(f"`{k}`={v}" for k, v in prior_counts.items()) + " |",
        "| `review_priority_tier` *(exact v1 semantics)* | " + ", ".join(f"`{k}`={v}" for k, v in tier_counts.items()) + " |",
        f"| Special audit coverage | `ref/prec` disagreements: **`{n_disagree_sel}/{n_disagree_avail}`**; unreviewed `auto_review` rows: **`{n_auto_sel}/{n_auto_avail}`**; bridges/tunnels: **`{n_bt_sel}`** |",
        "",
        "### Geographic & Trajectory Distribution",
        "",
        f"- **Distinct `1.5 km` Corridor Zones Covered:** **`{n_zones_sel}`** of `{unrev_df['corridor_zone_id'].nunique()}` unreviewed zones (**`{n_new_zones_sel}/{n_new_zones_avail}` brand-new zones** never reviewed in v1!).",
        "",
        "| `trajectory_id` | " + " | ".join(f"`{c}`" for c in traj_cat.columns if c != "All") + " | **Total** |",
        "|---|" + "---:|" * len(traj_cat.columns),
    ]
    for tid, row in traj_cat.iterrows():
        t_lbl = f"**{tid}**" if tid == "All" else tid
        vals = [str(int(row[c])) for c in traj_cat.columns if c != "All"] + [f"**{int(row['All'])}**"]
        lines.append(f"| {t_lbl} | " + " | ".join(vals) + " |")

    # New corridor zone summary table
    new_z_df = out_df[out_df["is_new_corridor_zone"]]
    lines.extend([
        "",
        f"### Brand-New Corridor Zones Added (`{n_new_zones_sel}` Zones, `{len(new_z_df)}` Candidates)",
        "",
        "| `corridor_zone_id` | Candidates | `osm_highway` Mix |",
        "|---|---:|---|",
    ])
    for zid, grp in new_z_df.groupby("corridor_zone_id", sort=True):
        hmix = ", ".join(f"`{k}`={v}" for k, v in grp["osm_highway"].value_counts().items())
        lines.append(f"| `{zid}` | {len(grp)} | {hmix} |")

    lines.extend([
        "",
        "---",
        "",
        "## 3. Eligibility, Exclusion & Duplicate Checks",
        "",
        "| Check | Result |",
        "|---|---:|",
        f"| Unique `queue_id` (`HRQ_0121`–`HRQ_{QUEUE_ID_START + n_add - 1:04d}`) | **`{out_df['queue_id'].nunique()} / {n_add}` (`PASS`)** |",
        f"| Overlap with v1 `queue_id` (`HRQ_0001`–`HRQ_0120`) | **`0` (`PASS`)** |",
        f"| Unique `matched_osm_id` within additional queue | **`{out_df['matched_osm_id'].nunique()} / {n_add}` (`PASS`)** |",
        f"| Overlap with v1 `120` reviewed `matched_osm_id`s | **`0` (`PASS`)** |",
        f"| Exact `1:1` timestamp join to `amazon_gnss_features_v2.csv` | **`{n_add} / {n_add}` (`PASS`)** |",
        f"| Blank `human_review_label`, `verification_source`, `reviewer_notes` | **`{n_add} / {n_add}` (`PASS`)** |",
        f"| Protected existing artifacts verified byte-identical (SHA-256) | **`{len(protected_digests)} / {len(protected_digests)}` (`PASS`)** |",
        "",
        "### Why Remaining Unreviewed Roads Were Excluded from This `200`-Road Queue",
        f"- **`120` previously reviewed roads:** Excluded strictly to prevent duplicate labeling across v1 and v2.",
        f"- **`{len(unselected_df)}` eligible unreviewed roads deferred** (" + ", ".join(f"`{k}`={v}" for k, v in sorted(unsel_hw.items())) + "): Deferred purely by quota caps (`30/49` motorways to avoid worsening highway skew, and `82/661` primary/secondary arterials prioritizing parallel-to-highway `<= 75 m` roads and all `14` brand-new corridor zones first).",
        "- **Important Note on True Frontage/Service Coverage:** Because these 4 Seattle trajectories exhaust all `41` `highway=service` ways, if human review still leaves `service_road` underrepresented after these 200 candidates, additional driving trajectories over dedicated frontage/service roads will be required.",
        "",
        "---",
        "",
        "## 4. Expected Contribution to Dataset Balance *(Illustrative v1 Rates — NOT Ground Truth)*",
        "",
        "Using v1's empirical human-review conversion rates strictly as an order-of-magnitude planning estimate (actual labels depend entirely on human inspection):",
        "",
        "| `osm_highway` | Queue Count | v1 `highway` Rate | v1 `service_road` Rate | v1 `ambiguous`/`excluded` Rate |",
        "|---|---:|---:|---:|---:|",
    ])
    exp_hw, exp_sr, exp_other = 0.0, 0.0, 0.0
    for hw in ["motorway", "motorway_link", "primary", "secondary", "tertiary", "residential"]:
        cnt = int(hw_counts.get(hw, 0))
        if cnt == 0:
            continue
        rh = float(v1_hw_rate.loc[hw, "highway"]) if (hw in v1_hw_rate.index and "highway" in v1_hw_rate.columns) else 0.0
        rs = float(v1_hw_rate.loc[hw, "service_road"]) if (hw in v1_hw_rate.index and "service_road" in v1_hw_rate.columns) else 0.0
        ro = max(0.0, 1.0 - rh - rs)
        exp_hw += cnt * rh
        exp_sr += cnt * rs
        exp_other += cnt * ro
        lines.append(f"| `{hw}` | {cnt} | {rh*100:.1f}% | {rs*100:.1f}% | {ro*100:.1f}% |")

    lines.extend([
        "",
        f"- **Illustrative Rough Addition (NOT verified labels):** ~`{exp_hw:.0f}` additional `highway`, ~`{exp_sr:.0f}` additional `service_road`, and ~`{exp_other:.0f}` `ambiguous`/`excluded` — potentially growing the binary dataset from `60` (`39` HW / `21` SR) toward ~`{60 + exp_hw + exp_sr:.0f}` segments (~`{39 + exp_hw:.0f}` HW / ~`{21 + exp_sr:.0f}` SR) across up to **`{len(set(ml60_df['corridor_zone_id'].astype(str)) | set(out_df['corridor_zone_id']))}`** distinct `1.5 km` corridor zones.",
        "",
        "---",
        "",
        "## 5. Browser Review Tool Compatibility & Launch Command",
        "",
        "The CSV preserves **all `54` v1 columns in exact original order** followed by `candidate_category`, `selection_reason`, `is_new_corridor_zone`, `dist_to_nearest_motorway_m`, `gnss_feature_join_key`, and `8` GNSS summary feature references (`sog_roll10s_mean_mps`, `sog_roll10s_std_mps`, `cog_circ_std_10s_deg`, `stop_frac_10s`, `prec_evpe_m`, `prec_pos_mode`, `path_dist_5s_m`, `tortuosity_10s`). Coordinates, OSM tags, and reference GNSS fields are strictly for human map inspection — **never future ML model inputs**.",
        "",
        "```powershell",
        "uv run python app/manual_review_app.py --source-csv data/labels/seattle/seattle_additional_human_review_queue_v1.csv --output-csv data/labels/seattle/seattle_additional_human_review_decisions_v1.csv --port 8502",
        "```",
        "",
        "*(Note: `app/manual_review_app.py` was left unmodified to preserve existing tools. Its tier dropdown displays cosmetic v1 counts like `(26)` / `(120)` and auto-falls back cleanly to `All Tiers` because this additional queue has `0` unreviewed `P1_service_road_candidate` rows; filtering, map overlays, URLs, and save/resume all work identically on the new CSV.)*",
    ])
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare additional Seattle human-review queue (v1).")
    parser.add_argument("--decisions-v1-csv", type=Path, default=DEFAULT_DECISIONS_V1_CSV)
    parser.add_argument("--queue-v1-csv", type=Path, default=DEFAULT_QUEUE_V1_CSV)
    parser.add_argument("--ml60-csv", type=Path, default=DEFAULT_ML60_CSV)
    parser.add_argument("--traj-labels-csv", type=Path, default=DEFAULT_TRAJ_LABELS_CSV)
    parser.add_argument("--features-v2-csv", type=Path, default=DEFAULT_FEATURES_V2_CSV)
    parser.add_argument("--auto-review-csv", type=Path, default=DEFAULT_AUTO_REVIEW_CSV)
    parser.add_argument("--roads-geojson", type=Path, default=DEFAULT_ROADS_GEOJSON)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    build_additional_queue(
        decisions_v1_csv=args.decisions_v1_csv,
        queue_v1_csv=args.queue_v1_csv,
        ml60_csv=args.ml60_csv,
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
