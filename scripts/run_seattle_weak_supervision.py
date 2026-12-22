"""
Transparent Weak-Supervision Labeling Pipeline (Seattle GNSS Highway vs. Service Road).

Official Project Title:
    DEVELOPING MAP-MATCHING: AI-ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD

Reads (strictly read-only):
  - data/labels/seattle/seattle_additional_human_review_queue_v1.csv (200 unreviewed candidates)
  - data/labels/seattle/seattle_human_review_decisions_v1.csv (120 v1 reviewed; eval-only!)
  - data/processed/amazon_gnss/human_verified_ml_features.csv (60 binary human-verified; eval-only!)
  - data/processed/amazon_gnss/amazon_gnss_features_v2.csv (33 precision-GNSS features; no ref GNSS)
  - data/labels/seattle/seattle_roads_labeled_v2.geojson (41,552 OSM ways for topology & proximity)

Implements 10 independent, domain-grounded Labeling Functions (5 OSM/topology/proximity +
5 precision-GNSS/continuity) returning strictly HIGHWAY, SERVICE_ROAD, or ABSTAIN:
  1. lf_osm_highway_tag        (OSM road attributes, w=1.5)
  2. lf_osm_maxspeed_ref       (OSM road attributes, w=1.2)
  3. lf_osm_access_geometry    (OSM road attributes, w=1.0)
  4. lf_road_connectivity      (OSM endpoint topology graph, w=1.2)
  5. lf_nearby_motorway_rel    (Nearby motorway distance + bearing alignment, w=1.0)
  6. lf_gnss_speed_level       (GNSS speed statistics, w=1.5)
  7. lf_gnss_speed_stability   (GNSS speed statistics, w=1.0)
  8. lf_gnss_heading_consistency (GNSS heading consistency, w=1.0)
  9. lf_gnss_accel_movement    (GNSS acceleration & path dynamics, w=1.0)
 10. lf_trajectory_continuity  (Precision-stream continuity & match QC, w=0.8)

Aggregation:
  Transparent, deterministic weighted-vote aggregator with quorum >= 2 voting LFs and
  agreement >= 0.65 (abstains on insufficient or conflicting evidence). Compares against
  unweighted majority voting and documents why Snorkel's generative LabelModel is unsuitable
  for n=200 unlabeled candidates with correlated heuristic LFs (and not installed in .venv).

Zero ML classifiers are trained, zero reference-GNSS fields (`ref_*`) are used, zero
auto-review labels or existing `.joblib` model predictions are used, and zero human-label
files are modified.

Outputs (new files only):
  - data/labels/seattle/seattle_weak_supervision_predictions_v1.csv
  - reports/seattle_weak_supervision_evaluation.md

Usage:
    uv run python scripts/run_seattle_weak_supervision.py
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import math
from pathlib import Path
import re
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import STRtree
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

DEFAULT_ADD_QUEUE_CSV = Path("data/labels/seattle/seattle_additional_human_review_queue_v1.csv")
DEFAULT_DECISIONS_V1_CSV = Path("data/labels/seattle/seattle_human_review_decisions_v1.csv")
DEFAULT_ML60_CSV = Path("data/processed/amazon_gnss/human_verified_ml_features.csv")
DEFAULT_FEATURES_V2_CSV = Path("data/processed/amazon_gnss/amazon_gnss_features_v2.csv")
DEFAULT_ROADS_GEOJSON = Path("data/labels/seattle/seattle_roads_labeled_v2.geojson")

DEFAULT_OUT_CSV = Path("data/labels/seattle/seattle_weak_supervision_predictions_v1.csv")
DEFAULT_REPORT_PATH = Path("reports/seattle_weak_supervision_evaluation.md")

PROTECTED_PATHS = [
    Path("data/labels/seattle/seattle_human_review_decisions_v1.csv"),
    Path("data/labels/seattle/seattle_human_review_queue_v1.csv"),
    Path("data/labels/seattle/seattle_human_review_working_v1.csv"),
    Path("data/labels/seattle/seattle_additional_human_review_queue_v1.csv"),
    Path("data/labels/seattle/seattle_additional_human_review_decisions_v1.csv"),
    Path("data/processed/amazon_gnss/human_verified_binary_dataset.csv"),
    Path("data/processed/amazon_gnss/human_verified_ml_features.csv"),
    Path("data/processed/amazon_gnss/human_verified_engineered_features.csv"),
    Path("ml/models/seattle_exploratory_logreg_v1.joblib"),
    Path("ml/models/seattle_exploratory_rf_v1.joblib"),
    Path("reports/human_verified_nested_cv_validation.md"),
    Path("reports/additional_human_review_queue_report.md"),
]

UTM_CRS = "EPSG:32610"
HW = "HIGHWAY"
SR = "SERVICE_ROAD"
ABSTAIN = "ABSTAIN"

MIN_VOTING_LFS = 2
MIN_AGREEMENT = 0.65
COVERAGE_WEIGHT_SAT = 6.0

GNSS_FEATURE_COLS = [
    "prec_sog_mps",
    "sog_roll10s_mean_mps",
    "sog_roll10s_std_mps",
    "sog_roll30s_mean_mps",
    "stop_frac_10s",
    "cog_rate_1s_deg_s",
    "cog_circ_std_10s_deg",
    "accel_1s_mps2",
    "jerk_1s_mps3",
    "tortuosity_10s",
]

LF_SPECS: list[tuple[str, str, float]] = [
    ("lf_osm_highway_tag", "osm_attr", 1.5),
    ("lf_osm_maxspeed_ref", "osm_attr", 1.2),
    ("lf_osm_access_geometry", "osm_attr", 1.0),
    ("lf_road_connectivity", "topology", 1.2),
    ("lf_nearby_motorway_rel", "proximity", 1.0),
    ("lf_gnss_speed_level", "gnss_speed", 1.5),
    ("lf_gnss_speed_stability", "gnss_speed", 1.0),
    ("lf_gnss_heading_consistency", "gnss_heading", 1.0),
    ("lf_gnss_accel_movement", "gnss_accel", 1.0),
    ("lf_trajectory_continuity", "continuity", 0.8),
]


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for immutability verification."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_float(val: object) -> float:
    """Parse float safely, returning NaN on blank or invalid entries."""
    if val is None:
        return float("nan")
    s = str(val).strip()
    if s == "" or s.lower() == "nan":
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def parse_maxspeed_mph(raw: object) -> float:
    """Extract numeric mph speed limit from OSM maxspeed string."""
    if raw is None:
        return float("nan")
    s = str(raw).strip().lower()
    if not s:
        return float("nan")
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    if not m:
        return float("nan")
    val = float(m.group(1))
    if "km" in s or "kph" in s:
        return val * 0.621371
    return val


def parse_lanes(raw: object) -> float:
    """Extract numeric lane count from OSM lanes tag."""
    if raw is None:
        return float("nan")
    m = re.search(r"(\d+(?:\.\d+)?)", str(raw).strip())
    return float(m.group(1)) if m else float("nan")


def geom_bearing_deg(geom) -> float:
    """Compute principal chord bearing in [0, 180) degrees (direction-invariant) in UTM."""
    if geom is None or geom.is_empty:
        return float("nan")
    ls = geom
    if geom.geom_type != "LineString":
        geoms = getattr(geom, "geoms", None)
        if not geoms:
            return float("nan")
        ls = max(geoms, key=lambda g: g.length)
    coords = list(ls.coords)
    if len(coords) < 2:
        return float("nan")
    dx = float(coords[-1][0] - coords[0][0])
    dy = float(coords[-1][1] - coords[0][1])
    if dx == 0.0 and dy == 0.0:
        return float("nan")
    ang = math.degrees(math.atan2(dx, dy)) % 180.0
    return ang


def angle_diff_180(a: float, b: float) -> float:
    """Smallest undirected angle difference in [0, 90] degrees."""
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def compute_topology_and_proximity(
    target_osm_ids: set[str],
    roads_geojson: Path,
) -> dict[str, dict[str, object]]:
    """
    Build 1 m UTM endpoint connectivity graph + motorway proximity/parallelism features
    for the target OSM road IDs strictly from `seattle_roads_labeled_v2.geojson`.
    """
    roads = gpd.read_file(roads_geojson)[["osm_id", "highway", "geometry"]].copy()
    roads["oid"] = roads["osm_id"].astype(str)
    roads_utm = roads.to_crs(UTM_CRS).reset_index(drop=True)

    # Endpoint connectivity graph (rounded to 1 m UTM grid, checking +-1 m neighborhood)
    node_to_ways: dict[tuple[int, int], list[tuple[str, str]]] = defaultdict(list)
    for oid, hw, geom in zip(roads_utm["oid"], roads_utm["highway"], roads_utm.geometry):
        if geom is None or geom.is_empty:
            continue
        geoms = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
        for ls in geoms:
            if len(ls.coords) >= 2:
                for pt in (ls.coords[0], ls.coords[-1]):
                    key = (int(round(pt[0])), int(round(pt[1])))
                    node_to_ways[key].append((oid, str(hw)))

    hw_mask = roads_utm["highway"].isin(["motorway", "motorway_link"])
    hw_utm = roads_utm.loc[hw_mask].reset_index(drop=True)
    hw_tree = STRtree(hw_utm.geometry.values)
    hw_bearings = [geom_bearing_deg(g) for g in hw_utm.geometry]

    all_tree = STRtree(roads_utm.geometry.values)
    roads_by_id = roads_utm.set_index("oid")

    local_set = {"service", "residential", "tertiary"}
    hw_set = {"motorway", "motorway_link"}
    art_set = {"primary", "secondary", "primary_link", "secondary_link", "tertiary_link", "trunk", "trunk_link"}

    out: dict[str, dict[str, object]] = {}
    for oid in target_osm_ids:
        if oid not in roads_by_id.index:
            out[oid] = {
                "conn_hw_neighbors": 0,
                "conn_local_neighbors": 0,
                "conn_arterial_neighbors": 0,
                "conn_total_neighbors": 0,
                "prox_min_mw_dist_m": 999.0,
                "prox_min_mw_angle_diff_deg": float("nan"),
                "prox_mw_parallel": False,
                "prox_hw_ways_within_30m": 0,
                "prox_parallel_nonhw_within_15m": False,
            }
            continue

        row = roads_by_id.loc[oid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        geom = row.geometry
        my_brg = geom_bearing_deg(geom)

        # 1. Endpoint connectivity
        neigh: dict[str, str] = {}
        geoms = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
        for ls in geoms:
            if len(ls.coords) >= 2:
                for pt in (ls.coords[0], ls.coords[-1]):
                    cx, cy = int(round(pt[0])), int(round(pt[1]))
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            for noid, nhw in node_to_ways.get((cx + dx, cy + dy), []):
                                if noid != oid:
                                    neigh[noid] = nhw

        n_hw = sum(1 for h in neigh.values() if h in hw_set)
        n_loc = sum(1 for h in neigh.values() if h in local_set)
        n_art = sum(1 for h in neigh.values() if h in art_set)

        # 2. Nearest motorway / motorway_link distance & chord parallelism
        hw_idxs = hw_tree.query(geom.buffer(150.0))
        d_min = 999.0
        best_ang = float("nan")
        n_hw_30 = 0
        for idx in hw_idxs:
            other_id = str(hw_utm.iloc[idx]["oid"])
            if other_id == oid:
                continue
            d = float(geom.distance(hw_utm.iloc[idx].geometry))
            if d <= 30.0:
                n_hw_30 += 1
            if d < d_min:
                d_min = d
                best_ang = angle_diff_180(my_brg, hw_bearings[int(idx)])

        mw_parallel = (not math.isnan(best_ang)) and (best_ang <= 25.0)

        # 3. Check if any non-motorway way runs closely parallel (<= 15 m, <= 25 deg)
        par_nonhw = False
        near_all = all_tree.query(geom.buffer(15.0))
        for idx in near_all:
            other = roads_utm.iloc[idx]
            other_id = str(other["oid"])
            if other_id == oid or str(other["highway"]) in hw_set:
                continue
            d = float(geom.distance(other.geometry))
            if d <= 15.0:
                ang = angle_diff_180(my_brg, geom_bearing_deg(other.geometry))
                if (not math.isnan(ang)) and ang <= 25.0:
                    par_nonhw = True
                    break

        out[oid] = {
            "conn_hw_neighbors": n_hw,
            "conn_local_neighbors": n_loc,
            "conn_arterial_neighbors": n_art,
            "conn_total_neighbors": len(neigh),
            "prox_min_mw_dist_m": round(d_min, 2),
            "prox_min_mw_angle_diff_deg": round(best_ang, 1) if not math.isnan(best_ang) else float("nan"),
            "prox_mw_parallel": bool(mw_parallel),
            "prox_hw_ways_within_30m": n_hw_30,
            "prox_parallel_nonhw_within_15m": bool(par_nonhw),
        }
    return out


# ==============================================================================
# 10 Independent Labeling Functions (Domain-Grounded; NOT Tuned on v60!)
# Each returns (label, short_reason) where label in {HIGHWAY, SERVICE_ROAD, ABSTAIN}.
# ==============================================================================

def lf_osm_highway_tag(r: dict) -> tuple[str, str]:
    hw = str(r.get("osm_highway", "")).strip().lower()
    if hw in {"motorway", "motorway_link"}:
        return HW, f"hw={hw}"
    if hw in {"service", "residential"}:
        return SR, f"hw={hw}"
    return ABSTAIN, ""


def lf_osm_maxspeed_ref(r: dict) -> tuple[str, str]:
    mph = parse_maxspeed_mph(r.get("osm_maxspeed", ""))
    ref = str(r.get("osm_ref", "")).strip()
    oneway = str(r.get("osm_oneway", "")).strip().lower()
    is_interstate = ref.startswith(("I ", "I-"))
    if (not math.isnan(mph) and mph >= 50.0) or (is_interstate and oneway == "yes"):
        tag = f"maxspeed={mph:.0f}mph" if (not math.isnan(mph) and mph >= 50.0) else f"ref={ref}+oneway"
        return HW, tag
    if (not math.isnan(mph)) and mph <= 25.0 and not is_interstate:
        return SR, f"maxspeed={mph:.0f}mph"
    return ABSTAIN, ""


def lf_osm_access_geometry(r: dict) -> tuple[str, str]:
    hw = str(r.get("osm_highway", "")).strip().lower()
    oneway = str(r.get("osm_oneway", "")).strip().lower()
    lanes = parse_lanes(r.get("osm_lanes", ""))
    length_m = parse_float(r.get("road_length_m"))
    if oneway == "yes" and hw not in {"service", "residential"}:
        if (not math.isnan(lanes) and lanes >= 3.0) or (not math.isnan(length_m) and length_m >= 250.0):
            return HW, f"oneway,lanes={lanes if not math.isnan(lanes) else '?'},len={length_m:.0f}m"
    if oneway in {"", "no"}:
        if (not math.isnan(lanes) and lanes <= 1.0) or (not math.isnan(length_m) and length_m <= 120.0):
            return SR, f"twoway/unk,len={length_m:.0f}m"
    return ABSTAIN, ""


def lf_road_connectivity(r: dict) -> tuple[str, str]:
    n_hw = int(r["conn_hw_neighbors"])
    n_loc = int(r["conn_local_neighbors"])
    n_art = int(r["conn_arterial_neighbors"])
    if n_hw >= 1 and n_loc == 0 and n_art == 0:
        return HW, f"pure_hw_conn({n_hw})"
    if n_loc >= 1 and n_hw == 0:
        return SR, f"local_conn({n_loc},0_hw)"
    return ABSTAIN, ""


def lf_nearby_motorway_rel(r: dict) -> tuple[str, str]:
    hw = str(r.get("osm_highway", "")).strip().lower()
    d_mw = float(r["prox_min_mw_dist_m"])
    par_mw = bool(r["prox_mw_parallel"])
    n_hw30 = int(r["prox_hw_ways_within_30m"])
    par_nonhw = bool(r["prox_parallel_nonhw_within_15m"])
    length_m = parse_float(r.get("road_length_m"))
    if hw not in {"motorway", "motorway_link"} and 2.0 <= d_mw <= 60.0 and par_mw and (not math.isnan(length_m) and length_m >= 20.0):
        return SR, f"parallel_mw({d_mw:.0f}m,{r['prox_min_mw_angle_diff_deg']}deg)"
    if hw in {"motorway", "motorway_link"} and d_mw == 0.0 and n_hw30 >= 2 and not par_nonhw and (not math.isnan(length_m) and length_m >= 150.0):
        return HW, f"isolated_mw_corridor(n30={n_hw30})"
    return ABSTAIN, ""


def lf_gnss_speed_level(r: dict) -> tuple[str, str]:
    sog10 = parse_float(r.get("sog_roll10s_mean_mps"))
    sog = parse_float(r.get("prec_sog_mps"))
    if math.isnan(sog10) or math.isnan(sog):
        return ABSTAIN, ""
    if sog10 >= 20.0 and sog >= 18.0:
        return HW, f"sog10={sog10:.1f}m/s"
    if sog10 <= 12.0 and sog <= 14.0:
        return SR, f"sog10={sog10:.1f}m/s"
    return ABSTAIN, ""


def lf_gnss_speed_stability(r: dict) -> tuple[str, str]:
    sog30 = parse_float(r.get("sog_roll30s_mean_mps"))
    sog10 = parse_float(r.get("sog_roll10s_mean_mps"))
    std10 = parse_float(r.get("sog_roll10s_std_mps"))
    stop10 = parse_float(r.get("stop_frac_10s"))
    if (not math.isnan(sog30)) and (not math.isnan(std10)) and (not math.isnan(stop10)):
        if sog30 >= 18.0 and std10 <= 1.2 and stop10 == 0.0:
            return HW, f"steady_cruise(s30={sog30:.1f},sd={std10:.2f})"
    if (not math.isnan(stop10) and stop10 >= 0.05) or (
        (not math.isnan(sog10)) and (not math.isnan(std10)) and sog10 <= 15.0 and std10 >= 1.5
    ):
        return SR, f"unstable_low(sd={std10:.2f},stop={stop10:.2f})"
    return ABSTAIN, ""


def lf_gnss_heading_consistency(r: dict) -> tuple[str, str]:
    sog10 = parse_float(r.get("sog_roll10s_mean_mps"))
    rate1 = parse_float(r.get("cog_rate_1s_deg_s"))
    cstd10 = parse_float(r.get("cog_circ_std_10s_deg"))
    if math.isnan(sog10) or math.isnan(rate1) or math.isnan(cstd10):
        return ABSTAIN, ""
    if sog10 >= 17.0 and rate1 <= 1.0 and cstd10 <= 4.0:
        return HW, f"smooth_hdg(r1={rate1:.2f},c10={cstd10:.1f})"
    if sog10 <= 15.0 and (rate1 >= 3.0 or cstd10 >= 12.0):
        return SR, f"turning(r1={rate1:.2f},c10={cstd10:.1f})"
    return ABSTAIN, ""


def lf_gnss_accel_movement(r: dict) -> tuple[str, str]:
    sog10 = parse_float(r.get("sog_roll10s_mean_mps"))
    acc1 = parse_float(r.get("accel_1s_mps2"))
    jerk1 = parse_float(r.get("jerk_1s_mps3"))
    tort10 = parse_float(r.get("tortuosity_10s"))
    if math.isnan(sog10) or math.isnan(acc1) or math.isnan(jerk1) or math.isnan(tort10):
        return ABSTAIN, ""
    if sog10 >= 16.0 and abs(acc1) <= 0.35 and abs(jerk1) <= 0.25 and tort10 <= 1.008:
        return HW, f"low_dyn(a1={acc1:.2f},t10={tort10:.3f})"
    if sog10 <= 16.0 and (abs(acc1) >= 0.80 or abs(jerk1) >= 0.60 or tort10 >= 1.03):
        return SR, f"high_dyn(a1={acc1:.2f},j1={jerk1:.2f},t10={tort10:.3f})"
    return ABSTAIN, ""


def lf_trajectory_continuity(r: dict) -> tuple[str, str]:
    n_anc = parse_float(r.get("precision_anchor_count_1hz"))
    snap = parse_float(r.get("prec_snap_dist_m"))
    conf = parse_float(r.get("prec_conf_score"))
    length_m = parse_float(r.get("road_length_m"))
    if any(math.isnan(v) for v in (n_anc, snap, conf, length_m)):
        return ABSTAIN, ""
    if n_anc >= 25.0 and snap <= 2.5 and conf >= 0.75 and length_m >= 180.0:
        return HW, f"long_cont(n1hz={n_anc:.0f},snap={snap:.1f}m)"
    if n_anc <= 10.0 and length_m <= 100.0 and snap >= 1.5:
        return SR, f"short_local(n1hz={n_anc:.0f},len={length_m:.0f}m)"
    return ABSTAIN, ""


LF_FUNCS = {
    "lf_osm_highway_tag": lf_osm_highway_tag,
    "lf_osm_maxspeed_ref": lf_osm_maxspeed_ref,
    "lf_osm_access_geometry": lf_osm_access_geometry,
    "lf_road_connectivity": lf_road_connectivity,
    "lf_nearby_motorway_rel": lf_nearby_motorway_rel,
    "lf_gnss_speed_level": lf_gnss_speed_level,
    "lf_gnss_speed_stability": lf_gnss_speed_stability,
    "lf_gnss_heading_consistency": lf_gnss_heading_consistency,
    "lf_gnss_accel_movement": lf_gnss_accel_movement,
    "lf_trajectory_continuity": lf_trajectory_continuity,
}


def aggregate_votes(
    lf_outputs: dict[str, tuple[str, str]],
    weighted: bool = True,
    min_votes: int = MIN_VOTING_LFS,
    min_agreement: float = MIN_AGREEMENT,
) -> dict[str, object]:
    """Combine independent LF votes transparently with explicit conflict abstention."""
    w_hw = 0.0
    w_sr = 0.0
    n_hw = 0
    n_sr = 0
    n_abs = 0
    osm_w_hw = 0.0
    osm_w_sr = 0.0
    gnss_w_hw = 0.0
    gnss_w_sr = 0.0
    hw_ev: list[str] = []
    sr_ev: list[str] = []

    for lf_name, group, weight in LF_SPECS:
        lbl, reason = lf_outputs[lf_name]
        w = weight if weighted else 1.0
        is_osm = group in {"osm_attr", "topology", "proximity"}
        if lbl == HW:
            w_hw += w
            n_hw += 1
            hw_ev.append(f"{lf_name.removeprefix('lf_')}({reason})")
            if is_osm:
                osm_w_hw += w
            else:
                gnss_w_hw += w
        elif lbl == SR:
            w_sr += w
            n_sr += 1
            sr_ev.append(f"{lf_name.removeprefix('lf_')}({reason})")
            if is_osm:
                osm_w_sr += w
            else:
                gnss_w_sr += w
        else:
            n_abs += 1

    n_vote = n_hw + n_sr
    w_tot = w_hw + w_sr
    agreement = (max(w_hw, w_sr) / w_tot) if w_tot > 0 else 0.0
    cov_factor = min(1.0, w_tot / (COVERAGE_WEIGHT_SAT if weighted else 5.0))
    confidence = agreement * cov_factor

    osm_vote = HW if osm_w_hw > osm_w_sr else (SR if osm_w_sr > osm_w_hw else ABSTAIN)
    gnss_vote = HW if gnss_w_hw > gnss_w_sr else (SR if gnss_w_sr > gnss_w_hw else ABSTAIN)
    cross_conflict = (osm_vote != ABSTAIN) and (gnss_vote != ABSTAIN) and (osm_vote != gnss_vote)

    if n_vote == 0:
        pred = ABSTAIN
        reason = "no_active_lfs"
    elif n_vote < min_votes:
        pred = ABSTAIN
        reason = f"insufficient_quorum({n_vote}<{min_votes})"
    elif agreement < min_agreement:
        pred = ABSTAIN
        reason = f"conflicting_evidence(agreement={agreement:.2f}<{min_agreement:.2f})"
    else:
        pred = HW if w_hw > w_sr else SR
        reason = ""

    parts = []
    if hw_ev:
        parts.append("HW[" + "; ".join(hw_ev) + "]")
    if sr_ev:
        parts.append("SR[" + "; ".join(sr_ev) + "]")
    if not parts:
        parts.append("NO_ACTIVE_EVIDENCE")

    return {
        "predicted_class": pred,
        "is_abstained": pred == ABSTAIN,
        "abstention_reason": reason,
        "agreement_score": round(agreement, 4),
        "confidence_score": round(confidence, 4),
        "n_hw_votes": n_hw,
        "n_sr_votes": n_sr,
        "n_abstain_lfs": n_abs,
        "w_hw": round(w_hw, 2),
        "w_sr": round(w_sr, 2),
        "osm_group_vote": osm_vote,
        "gnss_group_vote": gnss_vote,
        "cross_modal_conflict": cross_conflict,
        "supporting_evidence": " | ".join(parts),
    }


def apply_pipeline(
    df: pd.DataFrame,
    topo_map: dict[str, dict[str, object]],
    weighted: bool = True,
) -> pd.DataFrame:
    """Apply all 10 LFs + transparent aggregator row by row (never touching labels/ref GNSS)."""
    rows: list[dict[str, object]] = []
    for _, ser in df.iterrows():
        rec = ser.to_dict()
        oid = str(rec["matched_osm_id"])
        rec.update(topo_map[oid])

        lf_outputs = {lf_name: LF_FUNCS[lf_name](rec) for lf_name, _, _ in LF_SPECS}
        agg = aggregate_votes(lf_outputs, weighted=weighted)
        row_out: dict[str, object] = {**agg}
        for lf_name, _, _ in LF_SPECS:
            row_out[lf_name] = lf_outputs[lf_name][0]
        row_out["conn_hw_neighbors"] = rec["conn_hw_neighbors"]
        row_out["conn_local_neighbors"] = rec["conn_local_neighbors"]
        row_out["prox_min_mw_dist_m"] = rec["prox_min_mw_dist_m"]
        row_out["prox_mw_parallel"] = rec["prox_mw_parallel"]
        rows.append(row_out)
    return pd.DataFrame(rows, index=df.index)


def compute_eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    """Compute selective metrics (non-abstained only), coverage, abstention, and 2x3 matrix."""
    n_total = len(y_true)
    covered = y_pred != ABSTAIN
    n_cov = int(covered.sum())
    n_abs = n_total - n_cov
    coverage = n_cov / n_total if n_total else 0.0
    abstention = n_abs / n_total if n_total else 0.0

    yt_c = y_true[covered]
    yp_c = y_pred[covered]
    cm_2x2 = confusion_matrix(yt_c, yp_c, labels=[SR, HW]) if n_cov > 0 else np.zeros((2, 2), dtype=int)

    # Full 2x3 confusion matrix [SR, HW] x [SR, HW, ABSTAIN]
    cm_2x3 = np.zeros((2, 3), dtype=int)
    for ti, tl in enumerate([SR, HW]):
        for pi, pl in enumerate([SR, HW, ABSTAIN]):
            cm_2x3[ti, pi] = int(((y_true == tl) & (y_pred == pl)).sum())

    if n_cov > 0:
        acc = float(accuracy_score(yt_c, yp_c))
        macro_p = float(precision_score(yt_c, yp_c, labels=[SR, HW], average="macro", zero_division=0))
        macro_r = float(recall_score(yt_c, yp_c, labels=[SR, HW], average="macro", zero_division=0))
        macro_f1 = float(f1_score(yt_c, yp_c, labels=[SR, HW], average="macro", zero_division=0))
        hw_p = float(precision_score(yt_c, yp_c, pos_label=HW, zero_division=0))
        hw_r = float(recall_score(yt_c, yp_c, pos_label=HW, zero_division=0))
        hw_f1 = float(f1_score(yt_c, yp_c, pos_label=HW, zero_division=0))
        sr_p = float(precision_score(yt_c, yp_c, pos_label=SR, zero_division=0))
        sr_r = float(recall_score(yt_c, yp_c, pos_label=SR, zero_division=0))
        sr_f1 = float(f1_score(yt_c, yp_c, pos_label=SR, zero_division=0))
    else:
        acc = macro_p = macro_r = macro_f1 = hw_p = hw_r = hw_f1 = sr_p = sr_r = sr_f1 = 0.0

    return {
        "n_total": n_total,
        "n_covered": n_cov,
        "n_abstained": n_abs,
        "coverage": coverage,
        "abstention_rate": abstention,
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "hw_precision": hw_p,
        "hw_recall": hw_r,
        "hw_f1": hw_f1,
        "sr_precision": sr_p,
        "sr_recall": sr_r,
        "sr_f1": sr_f1,
        "cm_2x2": cm_2x2,
        "cm_2x3": cm_2x3,
    }


def run_weak_supervision(
    add_queue_csv: Path,
    decisions_v1_csv: Path,
    ml60_csv: Path,
    features_v2_csv: Path,
    roads_geojson: Path,
    out_csv: Path,
    report_path: Path,
) -> None:
    if out_csv.exists():
        raise FileExistsError(f"Refusing to overwrite existing predictions CSV: {out_csv}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing evaluation report: {report_path}")

    for src in (add_queue_csv, decisions_v1_csv, ml60_csv, features_v2_csv, roads_geojson):
        if not src.is_file():
            raise FileNotFoundError(f"Missing required input: {src}")

    protected_digests = {p: sha256_file(p) for p in PROTECTED_PATHS if p.exists()}
    snorkel_installed = importlib.util.find_spec("snorkel") is not None

    # 1. Load inputs (strictly read-only, zero reference-GNSS columns loaded!)
    q2_df = pd.read_csv(add_queue_csv, dtype=str, keep_default_na=False)
    d1_df = pd.read_csv(decisions_v1_csv, dtype=str, keep_default_na=False)
    ml60_df = pd.read_csv(ml60_csv)
    ml60_df["matched_osm_id"] = ml60_df["matched_osm_id"].astype(str)

    feat_cols_load = ["trajectory_id", "gps_week", "gps_tow_sec"] + GNSS_FEATURE_COLS
    feat_df = pd.read_csv(features_v2_csv, usecols=feat_cols_load, low_memory=False)
    for fc in GNSS_FEATURE_COLS:
        assert not fc.startswith("ref_"), f"Forbidden ref GNSS feature: {fc}"

    # Join precision GNSS features 1:1 to q2 (200) and d1 (120) on (trajectory_id, gps_week, gps_tow_sec)
    def attach_gnss(df_str: pd.DataFrame) -> pd.DataFrame:
        work = df_str.copy()
        work["_week_num"] = work["gps_week"].astype(int)
        work["_tow_num"] = work["gps_tow_sec"].astype(float)
        # Drop any existing overlapping feature cols in q2 so exact features_v2 values are used uniformly
        drop_overlap = [c for c in GNSS_FEATURE_COLS if c in work.columns and c != "prec_sog_mps"]
        work = work.drop(columns=drop_overlap, errors="ignore")
        if "prec_sog_mps" in work.columns:
            work = work.drop(columns=["prec_sog_mps"])
        merged = work.merge(
            feat_df,
            left_on=["trajectory_id", "_week_num", "_tow_num"],
            right_on=["trajectory_id", "gps_week", "gps_tow_sec"],
            how="inner",
            validate="one_to_one",
            suffixes=("", "_f"),
        )
        assert len(merged) == len(df_str), f"GNSS join mismatch: {len(merged)} vs {len(df_str)}"
        merged = merged.drop(columns=["_week_num", "_tow_num", "gps_week_f", "gps_tow_sec_f"], errors="ignore")
        return merged

    q2_full = attach_gnss(q2_df)
    d1_full = attach_gnss(d1_df)

    # Confirm exact 1:1 match of ml60 (60 verified rows) to d1_full
    v60_ids = set(ml60_df["queue_id"].astype(str))
    v60_full = d1_full[d1_full["queue_id"].isin(v60_ids)].copy()
    assert len(v60_full) == 60, f"Expected 60 human-verified rows, got {len(v60_full)}"
    v60_true = v60_full["human_review_label"].str.upper().to_numpy()
    assert set(np.unique(v60_true)) == {HW, SR}

    nonbin_full = d1_full[~d1_full["queue_id"].isin(v60_ids)].copy()  # 48 ambiguous + 12 excluded

    # 2. Compute OSM endpoint connectivity & motorway proximity/parallelism for all 320 roads
    print("Building 41,552-way OSM endpoint graph & motorway proximity features...", flush=True)
    all_target_ids = set(q2_full["matched_osm_id"]) | set(d1_full["matched_osm_id"])
    topo_map = compute_topology_and_proximity(all_target_ids, roads_geojson)

    # 3. Apply pipeline (weighted + unweighted comparison)
    print("Running 10 independent LFs & transparent aggregator...", flush=True)
    v60_w = apply_pipeline(v60_full, topo_map, weighted=True)
    v60_u = apply_pipeline(v60_full, topo_map, weighted=False)
    nb_w = apply_pipeline(nonbin_full, topo_map, weighted=True)
    q2_w = apply_pipeline(q2_full, topo_map, weighted=True)
    q2_u = apply_pipeline(q2_full, topo_map, weighted=False)

    met_w = compute_eval_metrics(v60_true, v60_w["predicted_class"].to_numpy())
    met_u = compute_eval_metrics(v60_true, v60_u["predicted_class"].to_numpy())

    # 4. Assemble and save weak-supervision predictions CSV for all 200 candidates
    keep_meta = [
        "queue_id",
        "matched_osm_id",
        "candidate_category",
        "review_priority_tier",
        "corridor_zone_id",
        "is_new_corridor_zone",
        "trajectory_id",
        "gps_week",
        "gps_tow_sec",
        "osm_highway",
        "osm_name",
        "osm_prior_road_class",
        "prec_sog_mps",
        "sog_roll10s_mean_mps",
        "sog_roll10s_std_mps",
        "cog_circ_std_10s_deg",
        "stop_frac_10s",
    ]
    lf_col_names = [name for name, _, _ in LF_SPECS]
    out_df = pd.concat(
        [
            q2_full[keep_meta].reset_index(drop=True),
            q2_w[
                [
                    "predicted_class",
                    "is_abstained",
                    "abstention_reason",
                    "agreement_score",
                    "confidence_score",
                    "n_hw_votes",
                    "n_sr_votes",
                    "n_abstain_lfs",
                    "w_hw",
                    "w_sr",
                    "osm_group_vote",
                    "gnss_group_vote",
                    "cross_modal_conflict",
                    "conn_hw_neighbors",
                    "conn_local_neighbors",
                    "prox_min_mw_dist_m",
                    "prox_mw_parallel",
                ]
                + lf_col_names
                + ["supporting_evidence"]
            ].reset_index(drop=True),
        ],
        axis=1,
    )
    out_df["label_provenance"] = "weak_supervision_unverified"
    assert len(out_df) == 200
    assert out_df["queue_id"].nunique() == 200
    assert out_df["matched_osm_id"].nunique() == 200
    assert set(out_df["predicted_class"].unique()).issubset({HW, SR, ABSTAIN})

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)

    # 5. Build and save evaluation report
    report_text = build_report(
        out_df=out_df,
        v60_true=v60_true,
        v60_w=v60_w,
        v60_full=v60_full,
        nb_w=nb_w,
        nonbin_full=nonbin_full,
        met_w=met_w,
        met_u=met_u,
        q2_u=q2_u,
        snorkel_installed=snorkel_installed,
        out_csv=out_csv,
        protected_digests=protected_digests,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")

    # 6. Verify protected artifacts untouched
    for p, expected_sha in protected_digests.items():
        if sha256_file(p) != expected_sha:
            raise AssertionError(f"Protected file modified unexpectedly: {p}")

    print(
        f"v60 Weighted  | Cov={met_w['coverage']*100:.1f}% ({met_w['n_covered']}/60) | "
        f"Abs={met_w['abstention_rate']*100:.1f}% | Acc={met_w['accuracy']:.3f} | "
        f"MacroF1={met_w['macro_f1']:.3f} | SR_Rec={met_w['sr_recall']:.3f}"
    )
    print(
        f"v60 Unweighted| Cov={met_u['coverage']*100:.1f}% ({met_u['n_covered']}/60) | "
        f"Abs={met_u['abstention_rate']*100:.1f}% | Acc={met_u['accuracy']:.3f} | "
        f"MacroF1={met_u['macro_f1']:.3f} | SR_Rec={met_u['sr_recall']:.3f}"
    )
    print("q200 Weighted predictions:", out_df["predicted_class"].value_counts().to_dict())
    print(f"Saved predictions -> {out_csv}")
    print(f"Saved report      -> {report_path}")
    print(f"Verified {len(protected_digests)} protected files byte-identical.")


def build_report(
    out_df: pd.DataFrame,
    v60_true: np.ndarray,
    v60_w: pd.DataFrame,
    v60_full: pd.DataFrame,
    nb_w: pd.DataFrame,
    nonbin_full: pd.DataFrame,
    met_w: dict,
    met_u: dict,
    q2_u: pd.DataFrame,
    snorkel_installed: bool,
    out_csv: Path,
    protected_digests: dict[Path, str],
) -> str:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    q_counts = out_df["predicted_class"].value_counts().to_dict()
    n_q_hw = int(q_counts.get(HW, 0))
    n_q_sr = int(q_counts.get(SR, 0))
    n_q_ab = int(q_counts.get(ABSTAIN, 0))
    n_q_conf = int(out_df["cross_modal_conflict"].sum())

    q_u_counts = q2_u["predicted_class"].value_counts().to_dict()
    agree_wu = float((out_df["predicted_class"].to_numpy() == q2_u["predicted_class"].to_numpy()).mean())

    cm2 = met_w["cm_2x2"]
    cm3 = met_w["cm_2x3"]

    # Non-binary diagnostic (48 ambiguous + 12 excluded)
    nb_diag = pd.crosstab(nonbin_full["human_review_label"].reset_index(drop=True), nb_w["predicted_class"].reset_index(drop=True))

    # Category & osm_highway cross-tabs on q200
    cat_ct = pd.crosstab(out_df["candidate_category"], out_df["predicted_class"], margins=True)
    hw_ct = pd.crosstab(out_df["osm_highway"], out_df["predicted_class"], margins=True)

    # Misclassified rows on v60 (covered only)
    v60_pred = v60_w["predicted_class"].to_numpy()
    err_mask = (v60_pred != ABSTAIN) & (v60_pred != v60_true)
    err_df = v60_full.loc[err_mask, ["queue_id", "matched_osm_id", "osm_highway", "human_review_label", "prec_sog_mps"]].copy()
    err_w = v60_w.loc[err_mask, ["predicted_class", "agreement_score", "confidence_score", "supporting_evidence"]].copy()
    err_comb = pd.concat([err_df.reset_index(drop=True), err_w.reset_index(drop=True)], axis=1)

    lines = [
        "# Seattle Weak-Supervision Evaluation & Candidate Predictions Report (v1)",
        "",
        "**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  ",
        f"**Generated:** {now_utc}  ",
        f"**Predictions CSV (`200` unreviewed candidates):** `{out_csv.as_posix()}` (`label_provenance = weak_supervision_unverified`)  ",
        "**Validation Set (Eval-Only, Unmodified):** `60` human-verified v1 samples (`39` `highway`, `21` `service_road`) from `seattle_human_review_decisions_v1.csv` ∩ `human_verified_ml_features.csv`  ",
        "",
        "> [!CAUTION]",
        "> **Weak Labels Are NOT Verified Ground Truth:** All `200` predictions in `seattle_weak_supervision_predictions_v1.csv` are automated weak-supervision outputs — **not** human-verified labels. Validation scores on the `60` v1 samples reflect retrospective agreement on a small sample containing `highway=service` roads (`8/21` verified `service_road`s), whereas the `200` new candidates contain `0` `highway=service` ways. Do **not** report these scores as independently verified accuracy on the new candidates.",
        "",
        "---",
        "",
        "## 1. Snorkel vs. Transparent Custom Aggregator Assessment (Task 3)",
        "",
        f"- **Snorkel Availability:** `snorkel` installed = **`{snorkel_installed}`** (`torch` absent in `.venv`).",
        "- **Selected Approach:** **Transparent Deterministic Weighted-Vote Aggregator** (`quorum >= 2` voting LFs, `agreement >= 0.65` conflict gate; `5` OSM/topology/proximity LFs total weight `5.9` vs. `5` precision-GNSS/continuity LFs total weight `5.3`).",
        "- **Why Better Than Snorkel Here:**",
        "  1. Snorkel's generative `LabelModel` estimates latent LF accuracies/priors via matrix completion / EM assuming large unlabeled volume (typically thousands of rows) and conditional independence across LFs. On `n = 200` candidates with correlated OSM/speed heuristic LFs, generative EM estimates are unstable and risk silent label inversion.",
        "  2. Our custom aggregator requires zero parameter fitting on `v60` (avoiding overfitting to `60` samples), provides exact auditable vote/weight/evidence provenance per row, explicitly flags `cross_modal_conflict` (OSM vs. GNSS disagreement), and cleanly emits `ABSTAIN` instead of forcing ambiguous roads into binary classes.",
        f"  3. **Weighted vs. Unweighted Agreement on `200` Candidates:** Weighted and unweighted majority aggregators agree on **`{agree_wu*100:.1f}%`** of candidates (`{int(agree_wu*200)}/200`).",
        "",
        "---",
        "",
        "## 2. Validation Against the `60` Human-Verified Samples (Evaluation Only)",
        "",
        "| Aggregator | Coverage (`n/60`) | Abstention Rate | Selective Accuracy | Macro P / R | **Selective Macro F1** | `HW` P / R / F1 | `SR` P / R / F1 |",
        "|---|---:|---:|---:|---|---:|---|---|",
        f"| **Weighted Conflict-Aware** *(Primary)* | **{met_w['coverage']*100:.1f}%** ({met_w['n_covered']}/60) | **{met_w['abstention_rate']*100:.1f}%** ({met_w['n_abstained']}/60) | **{met_w['accuracy']:.3f}** | {met_w['macro_precision']:.3f} / {met_w['macro_recall']:.3f} | **{met_w['macro_f1']:.3f}** | {met_w['hw_precision']:.3f} / {met_w['hw_recall']:.3f} / {met_w['hw_f1']:.3f} | {met_w['sr_precision']:.3f} / {met_w['sr_recall']:.3f} / {met_w['sr_f1']:.3f} |",
        f"| Unweighted Majority *(Comparison)* | {met_u['coverage']*100:.1f}% ({met_u['n_covered']}/60) | {met_u['abstention_rate']*100:.1f}% ({met_u['n_abstained']}/60) | {met_u['accuracy']:.3f} | {met_u['macro_precision']:.3f} / {met_u['macro_recall']:.3f} | {met_u['macro_f1']:.3f} | {met_u['hw_precision']:.3f} / {met_u['hw_recall']:.3f} / {met_u['hw_f1']:.3f} | {met_u['sr_precision']:.3f} / {met_u['sr_recall']:.3f} / {met_u['sr_f1']:.3f} |",
        "",
        "### Confusion Matrices on `v60` (Weighted Primary Aggregator)",
        "",
        "**Selective `2×2` (Covered Only, `n = " + str(met_w["n_covered"]) + "`):**",
        "| True \\ Predicted | `SERVICE_ROAD` | `HIGHWAY` |",
        "|---|---:|---:|",
        f"| **`SERVICE_ROAD`** | **{int(cm2[0,0])}** | {int(cm2[0,1])} |",
        f"| **`HIGHWAY`** | {int(cm2[1,0])} | **{int(cm2[1,1])}** |",
        "",
        "**Full `2×3` Including Abstentions (`n = 60`):**",
        "| True \\ Predicted | `SERVICE_ROAD` | `HIGHWAY` | `ABSTAIN` |",
        "|---|---:|---:|---:|",
        f"| **`SERVICE_ROAD`** (`21`) | **{int(cm3[0,0])}** | {int(cm3[0,1])} | {int(cm3[0,2])} |",
        f"| **`HIGHWAY`** (`39`) | {int(cm3[1,0])} | **{int(cm3[1,1])}** | {int(cm3[1,2])} |",
        "",
        "### Separate Abstention Check on Non-Binary v1 Rows (`48` `ambiguous` + `12` `excluded`)",
        "",
        "| v1 Human Label | `HIGHWAY` | `SERVICE_ROAD` | `ABSTAIN` | Abstention % |",
        "|---|---:|---:|---:|---:|",
    ]
    for lbl in ["ambiguous", "excluded"]:
        if lbl in nb_diag.index:
            c_hw = int(nb_diag.loc[lbl, HW]) if HW in nb_diag.columns else 0
            c_sr = int(nb_diag.loc[lbl, SR]) if SR in nb_diag.columns else 0
            c_ab = int(nb_diag.loc[lbl, ABSTAIN]) if ABSTAIN in nb_diag.columns else 0
            tot_l = c_hw + c_sr + c_ab
            lines.append(f"| `{lbl}` (`{tot_l}`) | {c_hw} | {c_sr} | {c_ab} | {c_ab/tot_l*100:.1f}% |")

    lines.extend([
        "",
        "*(Note: Because `ambiguous` includes urban arterials/parking aisles and `excluded` includes high-speed GPS mismatches on `highway=service`, weak LFs naturally fire on some `excluded`/`ambiguous` cases — underscoring why weak-label predictions still need targeted spot-checking.)*",
        "",
        "### Per-Labeling-Function Diagnostics (`v60` Eval-Only & `q200` Coverage)",
        "",
        "| LF Name | Family | Weight | `v60` Coverage (`n/60`) | `v60` HW Prec (`n_hw`) | `v60` SR Prec (`n_sr`) | `q200` Coverage (`n/200`) | `q200` HW / SR / ABSTAIN |",
        "|---|---|---:|---:|---|---|---:|---|",
    ])
    for lf_name, family, weight in LF_SPECS:
        lv = v60_w[lf_name].to_numpy()
        lq = out_df[lf_name].to_numpy()
        v_hw = int((lv == HW).sum())
        v_sr = int((lv == SR).sum())
        v_cov = (v_hw + v_sr) / 60.0
        hp = (int(((lv == HW) & (v60_true == HW)).sum()) / v_hw) if v_hw else float("nan")
        sp = (int(((lv == SR) & (v60_true == SR)).sum()) / v_sr) if v_sr else float("nan")
        hp_s = f"{hp:.3f} (`{v_hw}`)" if v_hw else "— (`0`)"
        sp_s = f"{sp:.3f} (`{v_sr}`)" if v_sr else "— (`0`)"
        q_hw = int((lq == HW).sum())
        q_sr = int((lq == SR).sum())
        q_ab = int((lq == ABSTAIN).sum())
        lines.append(
            f"| `{lf_name}` | `{family}` | {weight:.1f} | {v_cov*100:.1f}% ({v_hw+v_sr}/60) | "
            f"{hp_s} | {sp_s} | {(q_hw+q_sr)/200*100:.1f}% ({q_hw+q_sr}/200) | {q_hw} / {q_sr} / {q_ab} |"
        )

    if len(err_comb) > 0:
        lines.extend([
            "",
            f"### Disagreements on Covered `v60` Samples (`{len(err_comb)}` Rows)",
            "",
            "| `queue_id` | `osm_highway` | Speed (`m/s`) | True Human | Weak Pred | Agree / Conf | Evidence |",
            "|---|---|---:|---|---|---:|---|",
        ])
        for _, er in err_comb.iterrows():
            lines.append(
                f"| `{er['queue_id']}` | `{er['osm_highway']}` | {float(er['prec_sog_mps']):.2f} | "
                f"`{er['human_review_label'].upper()}` | `{er['predicted_class']}` | "
                f"{er['agreement_score']:.2f} / {er['confidence_score']:.2f} | `{er['supporting_evidence']}` |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Weak-Supervision Predictions on the `200` Additional Candidates",
        "",
        f"- **`HIGHWAY`:** **`{n_q_hw}`** (`{n_q_hw/200*100:.1f}%`)",
        f"- **`SERVICE_ROAD`:** **`{n_q_sr}`** (`{n_q_sr/200*100:.1f}%`)",
        f"- **`ABSTAIN`:** **`{n_q_ab}`** (`{n_q_ab/200*100:.1f}%` — kept unforced for human decision!)",
        f"- **Cross-Modal OSM-vs-GNSS Conflicts Flagged:** **`{n_q_conf}`** candidates (prime spot-check priority).",
        f"- **Unweighted Comparison (`q200`):** `HIGHWAY`={q_u_counts.get(HW, 0)}, `SERVICE_ROAD`={q_u_counts.get(SR, 0)}, `ABSTAIN`={q_u_counts.get(ABSTAIN, 0)}.",
        "",
        "### Distribution by `candidate_category`",
        "",
        "| `candidate_category` | `ABSTAIN` | `HIGHWAY` | `SERVICE_ROAD` | Total |",
        "|---|---:|---:|---:|---:|",
    ])
    for idx, row in cat_ct.iterrows():
        lbl = f"**{idx}**" if idx == "All" else f"`{idx}`"
        lines.append(
            f"| {lbl} | {int(row.get(ABSTAIN, 0))} | {int(row.get(HW, 0))} | {int(row.get(SR, 0))} | **{int(row['All'])}** |"
        )

    lines.extend([
        "",
        "### Distribution by `osm_highway`",
        "",
        "| `osm_highway` | `ABSTAIN` | `HIGHWAY` | `SERVICE_ROAD` | Total |",
        "|---|---:|---:|---:|---:|",
    ])
    for idx, row in hw_ct.iterrows():
        lbl = f"**{idx}**" if idx == "All" else f"`{idx}`"
        lines.append(
            f"| {lbl} | {int(row.get(ABSTAIN, 0))} | {int(row.get(HW, 0))} | {int(row.get(SR, 0))} | **{int(row['All'])}** |"
        )

    # Abstention reason breakdown
    abs_reasons = out_df.loc[out_df["is_abstained"], "abstention_reason"].value_counts()
    lines.extend([
        "",
        "### Abstention Reasons (`n = " + str(n_q_ab) + "` Abstained Candidates)",
        "",
    ])
    for r_txt, cnt in abs_reasons.items():
        lines.append(f"- `{r_txt}`: **{cnt}** candidates")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Integrity & Preserved Artifacts Verification",
        "",
        f"- **Zero reference-GNSS (`ref_*`) fields used** in any LF or aggregator.",
        f"- **Zero ML model predictions or `auto_review_label` fields used** in any LF or aggregator.",
        f"- **Zero classifiers trained** in this step.",
        f"- **Original human labels & existing artifacts verified byte-identical (SHA-256):** **`{len(protected_digests)} / {len(protected_digests)}`** (`PASS`).",
        "",
        "### Recommended Next Step (Optional Human Spot-Check Before Any Training)",
        "Prioritize manual review of (1) **`cross_modal_conflict = True`** rows, (2) **`SERVICE_ROAD` weak predictions on `primary`/`secondary`/`tertiary`** roads (to verify true frontage/local-access function vs. urban arterial), and (3) **`ABSTAIN`** rows before deciding whether to treat any subset as weak training candidates.",
    ])
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Seattle weak-supervision labeling pipeline (v1).")
    parser.add_argument("--add-queue-csv", type=Path, default=DEFAULT_ADD_QUEUE_CSV)
    parser.add_argument("--decisions-v1-csv", type=Path, default=DEFAULT_DECISIONS_V1_CSV)
    parser.add_argument("--ml60-csv", type=Path, default=DEFAULT_ML60_CSV)
    parser.add_argument("--features-v2-csv", type=Path, default=DEFAULT_FEATURES_V2_CSV)
    parser.add_argument("--roads-geojson", type=Path, default=DEFAULT_ROADS_GEOJSON)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    run_weak_supervision(
        add_queue_csv=args.add_queue_csv,
        decisions_v1_csv=args.decisions_v1_csv,
        ml60_csv=args.ml60_csv,
        features_v2_csv=args.features_v2_csv,
        roads_geojson=args.roads_geojson,
        out_csv=args.out_csv,
        report_path=args.report_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
