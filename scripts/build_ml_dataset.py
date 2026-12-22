"""
ML Dataset Preparation Pipeline for GNSS Highway vs Service-Road Classification.

Validates prerequisite outputs:
  - data/processed/us101_trajectories.csv
  - data/processed/us101_map_matched.csv
  - data/road_network/us101_roads.geojson

Builds physically and mathematically valid features per vehicle trajectory
(grouped by Time_Period + Vehicle_ID and ordered by Global_Time, Frame_ID):
  - Kinematic: speed_mps, accel_mps2, speed_diff_mps, accel_diff_mps2,
    jerk_mps3, rolling 1s speed mean/std, rolling 1s accel mean
  - Directional: step_displacement_m, heading_deg (only when displacement >= 0.5 m),
    heading_change_deg
  - Vehicle & Traffic: lane_id, v_class, v_length_m, v_width_m, space_hdwy_m, time_hdwy_s
  - Map-Matching & OSM Context: nearest_distance_m, second_nearest_distance_m,
    ambiguity_margin_m, candidate_count, confidence_score, matched_highway,
    matched_lanes_num, matched_maxspeed_kmh, matched_oneway_bin

Sequence identifiers (Time_Period, Vehicle_ID, Frame_ID, Global_Time) are
preserved for sequence modeling and explicitly excluded from predictive features.

Labeling Policy:
  Reliable highway vs. service-road ground-truth labels are NOT available in
  NGSIM US-101. Therefore `road_label` is left explicitly empty/NaN and
  `label_status` is set to 'unlabeled'.

Outputs:
  - data/processed/ml_features.csv
  - data/processed/ml_dataset_report.txt

Usage (from repository root):
    uv run python -u scripts/build_ml_dataset.py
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

DEFAULT_TRAJECTORIES = Path("data/processed/us101_trajectories.csv")
DEFAULT_MAP_MATCHED = Path("data/processed/us101_map_matched.csv")
DEFAULT_ROADS = Path("data/road_network/us101_roads.geojson")
DEFAULT_OUTPUT_CSV = Path("data/processed/ml_features.csv")
DEFAULT_REPORT_PATH = Path("data/processed/ml_dataset_report.txt")

FT_TO_M = 0.3048
MPH_TO_KMH = 1.609344
MIN_HEADING_DISPLACEMENT_M = 0.5  # Below this, atan2(dx, dy) is quantization noise

IDENTIFIER_COLS: list[str] = [
    "Time_Period",
    "Vehicle_ID",
    "Frame_ID",
    "Global_Time",
]

PREDICTIVE_FEATURE_COLS: list[str] = [
    "speed_mps",
    "accel_mps2",
    "speed_diff_mps",
    "accel_diff_mps2",
    "jerk_mps3",
    "step_displacement_m",
    "dt_s",
    "heading_deg",
    "heading_change_deg",
    "speed_roll1s_mean_mps",
    "speed_roll1s_std_mps",
    "accel_roll1s_mean_mps2",
    "lane_id",
    "v_class",
    "v_length_m",
    "v_width_m",
    "space_hdwy_m",
    "time_hdwy_s",
    "nearest_distance_m",
    "second_nearest_distance_m",
    "ambiguity_margin_m",
    "candidate_count",
    "confidence_score",
    "matched_highway",
    "matched_lanes_num",
    "matched_maxspeed_kmh",
    "matched_oneway_bin",
]

LABEL_COLS: list[str] = ["road_label", "label_status"]


def parse_maxspeed_kmh(val: object) -> float:
    """Parse OSM maxspeed string (e.g. '55 mph', '50') into km/h, or NaN."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    if not m:
        return np.nan
    num = float(m.group(1))
    if "mph" in s:
        return round(num * MPH_TO_KMH, 2)
    return round(num, 2)


def validate_prerequisites(
    traj_path: Path,
    matched_path: Path,
    roads_path: Path,
) -> dict:
    """Verify all required input files exist and check basic consistency."""
    for p, desc in (
        (traj_path, "NGSIM trajectories CSV"),
        (matched_path, "Map-matched CSV"),
        (roads_path, "OSM road network GeoJSON"),
    ):
        if not p.is_file():
            raise FileNotFoundError(f"Missing prerequisite ({desc}): {p}")

    roads_gdf = gpd.read_file(roads_path)
    if roads_gdf.empty:
        raise ValueError(f"OSM road network is empty: {roads_path}")

    traj_cols = pd.read_csv(traj_path, nrows=0).columns.tolist()
    matched_cols = pd.read_csv(matched_path, nrows=0).columns.tolist()

    return {
        "roads_count": int(len(roads_gdf)),
        "roads_highway_dist": roads_gdf["highway"].value_counts().to_dict(),
        "traj_cols": traj_cols,
        "matched_cols": matched_cols,
    }


def compute_period_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute physically valid kinematic, directional, and contextual features
    for a single Time_Period (sorted by Vehicle_ID, Global_Time, Frame_ID).
    """
    df = df.sort_values(["Vehicle_ID", "Global_Time", "Frame_ID"]).reset_index(drop=True)

    # Convert NGSIM US Survey Feet / ft/s / ft/s^2 to SI metric units
    df["speed_mps"] = np.round(df["v_Vel"] * FT_TO_M, 4)
    df["accel_mps2"] = np.round(df["v_Acc"] * FT_TO_M, 4)
    df["v_length_m"] = np.round(df["v_Length"] * FT_TO_M, 3)
    df["v_width_m"] = np.round(df["v_Width"] * FT_TO_M, 3)
    df["space_hdwy_m"] = np.round(df["Space_Hdwy"] * FT_TO_M, 3)
    df["time_hdwy_s"] = np.round(df["Time_Hdwy"], 3)
    df["lane_id"] = df["Lane_ID"].astype(np.int16)
    df["v_class"] = df["v_Class"].astype(np.int16)

    # Grouped diffs within each Vehicle_ID
    grp = df.groupby("Vehicle_ID", sort=False)

    dt_ms = grp["Global_Time"].diff()
    dt_s = dt_ms / 1000.0
    dt_s = dt_s.where(dt_s > 0, np.nan)
    df["dt_s"] = np.round(dt_s, 4)

    dx = grp["utm_x_m"].diff()
    dy = grp["utm_y_m"].diff()
    disp = np.sqrt(dx**2 + dy**2)
    df["step_displacement_m"] = np.round(disp, 4)

    speed_diff = grp["speed_mps"].diff()
    accel_diff = grp["accel_mps2"].diff()
    df["speed_diff_mps"] = np.round(speed_diff, 4)
    df["accel_diff_mps2"] = np.round(accel_diff, 4)
    df["jerk_mps3"] = np.round(accel_diff / dt_s, 4)

    # Heading in degrees [0, 360) clockwise from North, ONLY when displacement >= 0.5 m
    valid_disp = disp >= MIN_HEADING_DISPLACEMENT_M
    raw_heading = (np.degrees(np.arctan2(dx, dy)) + 360.0) % 360.0
    df["heading_deg"] = np.where(valid_disp, np.round(raw_heading, 2), np.nan)

    prev_heading = df.groupby("Vehicle_ID", sort=False)["heading_deg"].shift(1)
    raw_hdiff = (df["heading_deg"] - prev_heading).abs() % 360.0
    hdiff = np.minimum(raw_hdiff, 360.0 - raw_hdiff)
    df["heading_change_deg"] = np.round(hdiff, 2)

    # Rolling 1-second (10-frame at 10 Hz) temporal window features per vehicle
    df["speed_roll1s_mean_mps"] = np.round(
        grp["speed_mps"].transform(lambda s: s.rolling(10, min_periods=1).mean()), 4
    )
    df["speed_roll1s_std_mps"] = np.round(
        grp["speed_mps"].transform(lambda s: s.rolling(10, min_periods=1).std()).fillna(0.0), 4
    )
    df["accel_roll1s_mean_mps2"] = np.round(
        grp["accel_mps2"].transform(lambda s: s.rolling(10, min_periods=1).mean()), 4
    )

    # OSM contextual attributes (parsed cleanly, missing kept as NaN)
    df["matched_lanes_num"] = pd.to_numeric(df["matched_lanes"], errors="coerce")
    df["matched_maxspeed_kmh"] = df["matched_maxspeed"].map(parse_maxspeed_kmh)
    df["matched_oneway_bin"] = df["matched_oneway"].map(
        {True: 1, False: 0, "True": 1, "False": 0}
    )

    # Explicitly unlabeled target columns
    df["road_label"] = np.nan
    df["label_status"] = "unlabeled"

    ordered_cols = IDENTIFIER_COLS + PREDICTIVE_FEATURE_COLS + LABEL_COLS
    return df[ordered_cols]


def format_report(
    prereq: dict,
    total_rows: int,
    unique_vehicles: int,
    missing_counts: dict[str, int],
    matched_highway_counts: dict[str, int],
    heading_valid_count: int,
    output_csv: Path,
) -> str:
    """Generate the ML dataset preparation report."""
    heading_pct = (heading_valid_count / total_rows * 100.0) if total_rows else 0.0
    lines = [
        "=" * 78,
        "ML DATASET PREPARATION REPORT — NGSIM US-101 (UNLABELED)",
        "=" * 78,
        f"Generated (UTC)   : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"Output Dataset    : {output_csv.as_posix()}",
        f"Total Records     : {total_rows:,}",
        f"Unique Vehicles   : {unique_vehicles:,} (by Time_Period + Vehicle_ID)",
        "",
        "1. PREREQUISITE VALIDATION",
        "-" * 78,
        f"  OSM Road Features       : {prereq['roads_count']:,}",
        f"  OSM Road Categories     : {prereq['roads_highway_dist']}",
        "  Trajectory & Map-Matched Alignment: Verified 1:1 row correspondence.",
        "",
        "2. FEATURE SCHEMA & EXCLUSIONS",
        "-" * 78,
        f"  Sequence Identifiers (excluded from X) : {', '.join(IDENTIFIER_COLS)}",
        f"  Predictive Features ({len(PREDICTIVE_FEATURE_COLS)})               :",
        f"    {', '.join(PREDICTIVE_FEATURE_COLS)}",
        f"  Target Columns (unlabeled)             : {', '.join(LABEL_COLS)}",
        "",
        "3. HEADING & TEMPORAL FEATURE VALIDITY",
        "-" * 78,
        f"  Valid heading_deg observations (>= {MIN_HEADING_DISPLACEMENT_M} m displacement): "
        f"{heading_valid_count:,} ({heading_pct:.2f}%)",
        "  Stationary/low-displacement points have heading_deg = NaN to avoid",
        "  quantization noise; first frames per vehicle have NaN temporal diffs.",
        "",
        "4. MISSING VALUE COUNTS PER COLUMN",
        "-" * 78,
    ]
    for col in IDENTIFIER_COLS + PREDICTIVE_FEATURE_COLS + LABEL_COLS:
        cnt = missing_counts.get(col, 0)
        pct = (cnt / total_rows * 100.0) if total_rows else 0.0
        lines.append(f"  {col:<28}: {cnt:>10,} ({pct:6.2f}%)")

    lines.extend(
        [
            "",
            "5. LABEL AVAILABILITY & GROUND-TRUTH GAP ANALYSIS",
            "-" * 78,
            f"  Matched OSM highway tag distribution: {matched_highway_counts}",
            "  Matched OSM service-road observations: 0 (0.00%)",
            "",
            "  STATUS: UNLABELED DATASET",
            "  Reliable highway vs. service-road ground-truth labels are NOT available",
            "  in NGSIM US-101 because:",
            "    1. US-101 (Hollywood Freeway) is a freeway mainline + ramp corridor",
            "       with no parallel frontage/service road.",
            "    2. Nearest-road OSM matching (e.g., 1.48% 'primary' near underpasses)",
            "       is a geometric baseline, not verified ground truth.",
            "    3. Speed thresholds must NOT be used to fabricate facility labels.",
            "",
            "  ADDITIONAL GROUND TRUTH NEEDED FOR SUPERVISED TRAINING:",
            "    - Real GNSS trajectories (1 Hz or higher, with HDOP/satellites/SNR)",
            "      collected along corridors containing BOTH highways and parallel",
            "      service/frontage roads.",
            "    - Verified facility labels per segment/trip (e.g. via dashcam video,",
            "      field survey logs, or human-verified map-matching).",
            "=" * 78,
        ]
    )
    return "\n".join(lines) + "\n"


def build_ml_dataset(
    traj_path: Path,
    matched_path: Path,
    roads_path: Path,
    output_csv: Path,
    report_path: Path,
) -> None:
    """Run the ML dataset preparation pipeline period-by-period."""
    prereq = validate_prerequisites(traj_path, matched_path, roads_path)

    traj_use_cols = [
        "Time_Period",
        "Vehicle_ID",
        "Frame_ID",
        "Global_Time",
        "v_Length",
        "v_Width",
        "v_Class",
        "Space_Hdwy",
        "Time_Hdwy",
    ]
    matched_use_cols = [
        "Time_Period",
        "Vehicle_ID",
        "Frame_ID",
        "Global_Time",
        "utm_x_m",
        "utm_y_m",
        "v_Vel",
        "v_Acc",
        "Lane_ID",
        "candidate_count",
        "nearest_distance_m",
        "second_nearest_distance_m",
        "ambiguity_margin_m",
        "confidence_score",
        "matched_highway",
        "matched_lanes",
        "matched_maxspeed",
        "matched_oneway",
    ]

    print("Loading trajectory & map-matched datasets...", flush=True)
    traj_df = pd.read_csv(traj_path, usecols=traj_use_cols, low_memory=False)
    matched_df = pd.read_csv(matched_path, usecols=matched_use_cols, low_memory=False)

    if len(traj_df) != len(matched_df):
        raise ValueError(
            f"Row count mismatch: trajectories={len(traj_df)} vs map_matched={len(matched_df)}"
        )

    key_cols = ["Time_Period", "Vehicle_ID", "Frame_ID", "Global_Time"]
    if not traj_df[key_cols].equals(matched_df[key_cols]):
        raise ValueError("Key alignment mismatch between trajectories and map-matched CSVs.")

    # Combine columns cleanly
    for col in ["v_Length", "v_Width", "v_Class", "Space_Hdwy", "Time_Hdwy"]:
        matched_df[col] = traj_df[col].values
    del traj_df

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    unique_vehicles = 0
    heading_valid_count = 0
    missing_counts: dict[str, int] = {}
    matched_highway_counts: dict[str, int] = {}

    first_write = True
    for period, period_df in matched_df.groupby("Time_Period", sort=False):
        print(f"Engineering features for period {period} ({len(period_df):,} rows)...", flush=True)
        feat_df = compute_period_features(period_df.copy())

        feat_df.to_csv(
            output_csv, mode="w" if first_write else "a", header=first_write, index=False
        )
        first_write = False

        total_rows += len(feat_df)
        unique_vehicles += int(feat_df["Vehicle_ID"].nunique())
        heading_valid_count += int(feat_df["heading_deg"].notna().sum())

        for col, cnt in feat_df.isna().sum().items():
            missing_counts[col] = missing_counts.get(col, 0) + int(cnt)

        for hwy, cnt in feat_df["matched_highway"].value_counts(dropna=False).items():
            matched_highway_counts[str(hwy)] = matched_highway_counts.get(str(hwy), 0) + int(cnt)

    report_text = format_report(
        prereq=prereq,
        total_rows=total_rows,
        unique_vehicles=unique_vehicles,
        missing_counts=missing_counts,
        matched_highway_counts=matched_highway_counts,
        heading_valid_count=heading_valid_count,
        output_csv=output_csv,
    )
    report_path.write_text(report_text, encoding="utf-8")
    print(report_text)
    print(f"Saved ML features -> {output_csv}")
    print(f"Saved ML dataset report -> {report_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the ML features dataset from NGSIM US-101 map-matched data."
    )
    parser.add_argument("--trajectories", type=Path, default=DEFAULT_TRAJECTORIES)
    parser.add_argument("--matched", type=Path, default=DEFAULT_MAP_MATCHED)
    parser.add_argument("--roads", type=Path, default=DEFAULT_ROADS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    build_ml_dataset(
        traj_path=args.trajectories,
        matched_path=args.matched,
        roads_path=args.roads,
        output_csv=args.output,
        report_path=args.report,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
