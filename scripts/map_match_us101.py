"""
Initial Map-Matching Pipeline for NGSIM US-101 Trajectories & OpenStreetMap Roads.

Pipeline steps:
1. Verify coordinate reference systems (CRS) and spatial overlap across:
   - data/processed/us101_trajectories.csv (NGSIM Global_X, Global_Y in EPSG:2229)
   - data/road_network/us101_roads.geojson (OSM roads in EPSG:4326)
   - US-101.shp (EPSG:2229)
2. Project both trajectories and road segments into EPSG:32611 (WGS 84 / UTM zone 11N, meters).
3. Use a Shapely STRtree spatial index to find candidate road segments within
   a configurable search radius (default: 50 m) for each vehicle observation.
4. Compute distance to candidate roads, identify the nearest candidate, and
   calculate matching confidence indicators (distance score, ambiguity margin).
5. Flag observations exceeding the maximum match distance (default: 25 m) or
   with zero candidates as "unmatched" rather than forcing a poor match.
6. Save matched results to `data/processed/us101_map_matched.csv` and a summary
   report to `data/processed/us101_map_matching_summary.txt`.

Important: Nearest-road geometric matching is an initial baseline, NOT guaranteed
ground truth. Highway vs service-road labels are NOT assigned from speed alone.

Usage (from repository root):
    uv run python scripts/map_match_us101.py
    uv run python scripts/map_match_us101.py --candidate-radius 50 --max-distance 25 --chunk-size 200000
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
import shapely
from shapely import STRtree

DEFAULT_TRAJECTORIES = Path("data/processed/us101_trajectories.csv")
DEFAULT_ROADS = Path("data/road_network/us101_roads.geojson")
DEFAULT_SHAPEFILE = Path(
    "data/raw/ngsim/US-101-LosAngeles-CA/us-101-gis-files/gis-files/US-101.shp"
)
DEFAULT_OUTPUT_CSV = Path("data/processed/us101_map_matched.csv")
DEFAULT_SUMMARY_PATH = Path("data/processed/us101_map_matching_summary.txt")

NGSIM_CRS = "EPSG:2229"      # NAD83 / California zone 5 (US Survey Feet)
COMMON_CRS = "EPSG:32611"    # WGS 84 / UTM zone 11N (meters)

OSM_TAG_COLS: list[str] = [
    "osmid",
    "highway",
    "name",
    "lanes",
    "maxspeed",
    "oneway",
    "service",
    "ref",
]


def verify_spatial_alignment(
    traj_path: Path,
    roads_gdf_utm: gpd.GeoDataFrame,
    shapefile_path: Path,
) -> dict:
    """
    Verify that trajectory coordinates (EPSG:2229), US-101.shp (EPSG:2229),
    and OSM roads (reprojected to EPSG:32611) overlap spatially.
    """
    if not traj_path.is_file():
        raise FileNotFoundError(f"Trajectories file not found: {traj_path}")

    # Sample/scan Global_X and Global_Y bounds from trajectories
    xy_df = pd.read_csv(traj_path, usecols=["Global_X", "Global_Y"])
    tx_min, ty_min = float(xy_df["Global_X"].min()), float(xy_df["Global_Y"].min())
    tx_max, ty_max = float(xy_df["Global_X"].max()), float(xy_df["Global_Y"].max())

    transformer = Transformer.from_crs(NGSIM_CRS, COMMON_CRS, always_xy=True)
    traj_ux_min, traj_uy_min = transformer.transform(tx_min, ty_min)
    traj_ux_max, traj_uy_max = transformer.transform(tx_max, ty_max)

    road_ux_min, road_uy_min, road_ux_max, road_uy_max = [
        float(v) for v in roads_gdf_utm.total_bounds
    ]

    overlap_x = min(traj_ux_max, road_ux_max) - max(traj_ux_min, road_ux_min)
    overlap_y = min(traj_uy_max, road_uy_max) - max(traj_uy_min, road_uy_min)

    if overlap_x <= 0 or overlap_y <= 0:
        raise RuntimeError(
            "Spatial alignment check FAILED: NGSIM trajectories and OSM road network "
            "do not overlap in EPSG:32611.\n"
            f"  Trajectory UTM bounds: {(traj_ux_min, traj_uy_min, traj_ux_max, traj_uy_max)}\n"
            f"  OSM Roads UTM bounds : {(road_ux_min, road_uy_min, road_ux_max, road_uy_max)}"
        )

    shp_info = "Not checked (file missing)"
    if shapefile_path.is_file():
        shp_gdf = gpd.read_file(shapefile_path)
        if shp_gdf.crs is None:
            shp_gdf = shp_gdf.set_crs(NGSIM_CRS)
        shp_utm = shp_gdf.to_crs(COMMON_CRS)
        shp_bounds = [float(v) for v in shp_utm.total_bounds]
        shp_info = f"{tuple(round(v, 2) for v in shp_bounds)}"

    return {
        "total_trajectories_rows": int(len(xy_df)),
        "traj_utm_bounds": (traj_ux_min, traj_uy_min, traj_ux_max, traj_uy_max),
        "roads_utm_bounds": (road_ux_min, road_uy_min, road_ux_max, road_uy_max),
        "shapefile_utm_bounds": shp_info,
        "overlap_width_m": float(overlap_x),
        "overlap_height_m": float(overlap_y),
    }


def match_chunk(
    chunk_df: pd.DataFrame,
    transformer: Transformer,
    tree: STRtree,
    road_geoms: np.ndarray,
    road_attrs: pd.DataFrame,
    candidate_radius_m: float,
    max_distance_m: float,
) -> pd.DataFrame:
    """Map-match a chunk of trajectory rows against the road STRtree."""
    gx = chunk_df["Global_X"].to_numpy(dtype=np.float64)
    gy = chunk_df["Global_Y"].to_numpy(dtype=np.float64)
    ux, uy = transformer.transform(gx, gy)

    points = shapely.points(ux, uy)
    n = len(points)

    # Vectorized candidate search within candidate_radius_m
    pt_idx, rd_idx = tree.query(points, predicate="dwithin", distance=candidate_radius_m)

    candidate_count = np.zeros(n, dtype=np.int32)
    nearest_rd_idx = np.full(n, -1, dtype=np.int32)
    nearest_dist = np.full(n, np.nan, dtype=np.float64)
    second_dist = np.full(n, np.nan, dtype=np.float64)

    if len(pt_idx) > 0:
        # Compute exact Euclidean distances for all (point, candidate_road) pairs in C
        pair_dists = shapely.distance(points[pt_idx], road_geoms[rd_idx])

        # Sort by (point_index, distance) so the 1st and 2nd nearest per point are contiguous
        order = np.lexsort((pair_dists, pt_idx))
        pt_sorted = pt_idx[order]
        rd_sorted = rd_idx[order]
        dist_sorted = pair_dists[order]

        # Identify start indices of each unique point_index group
        unique_pts, first_pos, counts = np.unique(
            pt_sorted, return_index=True, return_counts=True
        )
        candidate_count[unique_pts] = counts
        nearest_rd_idx[unique_pts] = rd_sorted[first_pos]
        nearest_dist[unique_pts] = dist_sorted[first_pos]

        has_second = counts >= 2
        second_pts = unique_pts[has_second]
        second_pos = first_pos[has_second] + 1
        second_dist[second_pts] = dist_sorted[second_pos]

    # Determine matched vs unmatched (do not force poor matches)
    is_matched = (nearest_rd_idx >= 0) & (nearest_dist <= max_distance_m)
    ambiguity_margin = second_dist - nearest_dist
    confidence_score = np.where(
        is_matched, np.exp(-nearest_dist / 10.0), 0.0
    )

    match_confidence = np.where(
        ~is_matched,
        "unmatched",
        np.where(
            nearest_dist <= 5.0,
            "high",
            np.where(nearest_dist <= 15.0, "medium", "low"),
        ),
    )

    out = pd.DataFrame(
        {
            "Time_Period": chunk_df["Time_Period"].values,
            "Vehicle_ID": chunk_df["Vehicle_ID"].values,
            "Frame_ID": chunk_df["Frame_ID"].values,
            "Global_Time": chunk_df["Global_Time"].values,
            "Global_X": gx,
            "Global_Y": gy,
            "utm_x_m": np.round(ux, 3),
            "utm_y_m": np.round(uy, 3),
            "v_Vel": chunk_df["v_Vel"].values,
            "v_Acc": chunk_df["v_Acc"].values,
            "Lane_ID": chunk_df["Lane_ID"].values,
            "candidate_count": candidate_count,
            "nearest_distance_m": np.round(nearest_dist, 3),
            "second_nearest_distance_m": np.round(second_dist, 3),
            "ambiguity_margin_m": np.round(ambiguity_margin, 3),
            "confidence_score": np.round(confidence_score, 4),
            "match_confidence": match_confidence,
            "match_status": np.where(is_matched, "matched", "unmatched"),
        }
    )

    # Attach OSM attributes ONLY for matched rows
    safe_idx = np.where(is_matched, nearest_rd_idx, 0)
    for col in OSM_TAG_COLS:
        col_name = f"matched_{col}"
        if col in road_attrs.columns:
            vals = road_attrs[col].to_numpy()[safe_idx]
            out[col_name] = np.where(is_matched, vals, None)
        else:
            out[col_name] = None

    return out


def format_summary(
    alignment: dict,
    total_obs: int,
    matched_obs: int,
    unmatched_obs: int,
    dist_values: list[np.ndarray],
    highway_counts: dict[str, int],
    confidence_counts: dict[str, int],
    candidate_radius_m: float,
    max_distance_m: float,
    output_csv: Path,
) -> str:
    """Build the map-matching summary report."""
    if dist_values:
        all_d = np.concatenate(dist_values)
        d_min = float(np.min(all_d))
        d_p05 = float(np.percentile(all_d, 5))
        d_med = float(np.median(all_d))
        d_mean = float(np.mean(all_d))
        d_p95 = float(np.percentile(all_d, 95))
        d_p99 = float(np.percentile(all_d, 99))
        d_max = float(np.max(all_d))
    else:
        d_min = d_p05 = d_med = d_mean = d_p95 = d_p99 = d_max = math.nan

    match_pct = (matched_obs / total_obs * 100.0) if total_obs else 0.0
    unmatch_pct = (unmatched_obs / total_obs * 100.0) if total_obs else 0.0

    lines = [
        "=" * 78,
        "NGSIM US-101 INITIAL MAP-MATCHING SUMMARY REPORT",
        "=" * 78,
        f"Generated (UTC)         : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"Output File             : {output_csv.as_posix()}",
        f"Source Trajectory CRS   : {NGSIM_CRS} (NAD83 / California Zone 5, ftUS)",
        f"Common Analysis CRS     : {COMMON_CRS} (WGS 84 / UTM zone 11N, meters)",
        f"Candidate Search Radius : {candidate_radius_m:.1f} m",
        f"Max Match Distance      : {max_distance_m:.1f} m",
        "",
        "1. SPATIAL ALIGNMENT VERIFICATION",
        "-" * 78,
        f"  Trajectories UTM Bounds : {tuple(round(v, 2) for v in alignment['traj_utm_bounds'])}",
        f"  OSM Roads UTM Bounds    : {tuple(round(v, 2) for v in alignment['roads_utm_bounds'])}",
        f"  US-101.shp UTM Bounds   : {alignment['shapefile_utm_bounds']}",
        f"  Spatial Overlap (W x H) : {alignment['overlap_width_m']:.2f} m x "
        f"{alignment['overlap_height_m']:.2f} m",
        "",
        "2. MATCHING RESULTS",
        "-" * 78,
        f"  Total Observations      : {total_obs:,}",
        f"  Successfully Matched    : {matched_obs:,} ({match_pct:.2f}%)",
        f"  Unmatched (Poor Match)  : {unmatched_obs:,} ({unmatch_pct:.2f}%)",
        "",
        "  Confidence Breakdown:",
    ]
    for conf_lvl in ("high", "medium", "low", "unmatched"):
        cnt = confidence_counts.get(conf_lvl, 0)
        lines.append(f"    {conf_lvl:<12}: {cnt:,}")

    lines.extend(
        [
            "",
            "3. MATCHING DISTANCE STATISTICS (for matched observations, meters)",
            "-" * 78,
            f"  Min    : {d_min:.3f} m",
            f"  P05    : {d_p05:.3f} m",
            f"  Median : {d_med:.3f} m",
            f"  Mean   : {d_mean:.3f} m",
            f"  P95    : {d_p95:.3f} m",
            f"  P99    : {d_p99:.3f} m",
            f"  Max    : {d_max:.3f} m",
            "",
            "4. MATCHED ROAD CATEGORY DISTRIBUTION (OSM highway tag)",
            "-" * 78,
        ]
    )
    for cat, cnt in sorted(highway_counts.items(), key=lambda kv: -kv[1]):
        pct = (cnt / matched_obs * 100.0) if matched_obs else 0.0
        lines.append(f"  {cat:<18}: {cnt:>10,} ({pct:.2f}%)")

    lines.extend(
        [
            "",
            "5. METHODOLOGICAL NOTES",
            "-" * 78,
            "  - Nearest-road geometric matching is an initial baseline and is NOT",
            "    guaranteed ground truth (e.g. parallel ramps/lanes or overpasses).",
            "  - Observations beyond max_distance_m or without candidates are flagged",
            "    as 'unmatched' rather than forced onto a distant road.",
            "  - Highway vs service-road labels are NOT assigned from speed alone.",
            "=" * 78,
        ]
    )
    return "\n".join(lines) + "\n"


def run_map_matching(
    traj_path: Path,
    roads_path: Path,
    shapefile_path: Path,
    output_csv: Path,
    summary_path: Path,
    candidate_radius_m: float,
    max_distance_m: float,
    chunk_size: int,
) -> None:
    """Execute the full map-matching pipeline in memory-bounded chunks."""
    if not roads_path.is_file():
        raise FileNotFoundError(
            f"OSM road network GeoJSON not found: {roads_path}. "
            "Run scripts/collect_us101_osm_roads.py first."
        )

    print(f"Loading OSM road network from {roads_path}...", flush=True)
    roads_gdf = gpd.read_file(roads_path)
    if roads_gdf.empty:
        raise ValueError(f"OSM road network is empty: {roads_path}")

    roads_utm = roads_gdf.to_crs(COMMON_CRS).reset_index(drop=True)
    alignment = verify_spatial_alignment(traj_path, roads_utm, shapefile_path)
    print(
        f"Spatial alignment verified: overlap = "
        f"{alignment['overlap_width_m']:.1f} m x {alignment['overlap_height_m']:.1f} m",
        flush=True,
    )

    road_geoms = np.asarray(roads_utm.geometry.values)
    tree = STRtree(road_geoms)
    transformer = Transformer.from_crs(NGSIM_CRS, COMMON_CRS, always_xy=True)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    use_cols = [
        "Time_Period",
        "Vehicle_ID",
        "Frame_ID",
        "Global_Time",
        "Global_X",
        "Global_Y",
        "v_Vel",
        "v_Acc",
        "Lane_ID",
    ]

    total_obs = 0
    matched_obs = 0
    unmatched_obs = 0
    dist_values: list[np.ndarray] = []
    highway_counts: dict[str, int] = {}
    confidence_counts: dict[str, int] = {}

    first_chunk = True
    for idx, chunk in enumerate(
        pd.read_csv(traj_path, usecols=use_cols, chunksize=chunk_size), start=1
    ):
        matched_df = match_chunk(
            chunk_df=chunk,
            transformer=transformer,
            tree=tree,
            road_geoms=road_geoms,
            road_attrs=roads_utm,
            candidate_radius_m=candidate_radius_m,
            max_distance_m=max_distance_m,
        )

        matched_df.to_csv(
            output_csv, mode="w" if first_chunk else "a", header=first_chunk, index=False
        )
        first_chunk = False

        n_chunk = len(matched_df)
        is_m = matched_df["match_status"] == "matched"
        n_m = int(is_m.sum())
        total_obs += n_chunk
        matched_obs += n_m
        unmatched_obs += n_chunk - n_m

        if n_m > 0:
            dist_values.append(
                matched_df.loc[is_m, "nearest_distance_m"].to_numpy(dtype=np.float64)
            )
            for hwy, cnt in matched_df.loc[is_m, "matched_highway"].value_counts().items():
                highway_counts[str(hwy)] = highway_counts.get(str(hwy), 0) + int(cnt)

        for conf, cnt in matched_df["match_confidence"].value_counts().items():
            confidence_counts[str(conf)] = confidence_counts.get(str(conf), 0) + int(cnt)

        print(
            f"  Chunk {idx}: processed {total_obs:,} rows "
            f"(matched={matched_obs:,}, unmatched={unmatched_obs:,})",
            flush=True,
        )

    report = format_summary(
        alignment=alignment,
        total_obs=total_obs,
        matched_obs=matched_obs,
        unmatched_obs=unmatched_obs,
        dist_values=dist_values,
        highway_counts=highway_counts,
        confidence_counts=confidence_counts,
        candidate_radius_m=candidate_radius_m,
        max_distance_m=max_distance_m,
        output_csv=output_csv,
    )
    summary_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved map-matched trajectories -> {output_csv}")
    print(f"Saved summary report -> {summary_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Initial map-matching pipeline for NGSIM US-101 trajectories."
    )
    parser.add_argument("--trajectories", type=Path, default=DEFAULT_TRAJECTORIES)
    parser.add_argument("--roads", type=Path, default=DEFAULT_ROADS)
    parser.add_argument("--shapefile", type=Path, default=DEFAULT_SHAPEFILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--candidate-radius", type=float, default=50.0)
    parser.add_argument("--max-distance", type=float, default=25.0)
    parser.add_argument("--chunk-size", type=int, default=250_000)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    run_map_matching(
        traj_path=args.trajectories,
        roads_path=args.roads,
        shapefile_path=args.shapefile,
        output_csv=args.output,
        summary_path=args.summary,
        candidate_radius_m=args.candidate_radius,
        max_distance_m=args.max_distance,
        chunk_size=args.chunk_size,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
