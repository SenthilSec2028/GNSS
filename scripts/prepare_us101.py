"""
NGSIM US-101 Trajectory Data Preparation & Quality Audit Script.

Loads the three NGSIM US-101 trajectory CSV files:
  - trajectories-0750am-0805am.csv
  - trajectories-0805am-0820am.csv
  - trajectories-0820am-0835am.csv

Performs schema validation, missing-value checks, duplicate detection,
invalid-numeric checks, and speed/acceleration summaries. Combines the
datasets into `data/processed/us101_trajectories.csv` and writes a detailed
audit report to `data/processed/data_quality_report.txt`.

Raw files are strictly read-only and never modified.

Usage (from repository root):
    uv run python scripts/prepare_us101.py
    uv run python scripts/prepare_us101.py --input-dir data/raw/ngsim/US-101-LosAngeles-CA/us-101-vehicle-trajectory-data/vehicle-trajectory-data --output-csv data/processed/us101_trajectories.csv --report-path data/processed/data_quality_report.txt
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd

EXPECTED_COLUMNS: list[str] = [
    "Vehicle_ID",
    "Frame_ID",
    "Total_Frames",
    "Global_Time",
    "Local_X",
    "Local_Y",
    "Global_X",
    "Global_Y",
    "v_Length",
    "v_Width",
    "v_Class",
    "v_Vel",
    "v_Acc",
    "Lane_ID",
    "Preceeding",
    "Following",
    "Space_Hdwy",
    "Time_Hdwy",
]

DEFAULT_RAW_DIR = Path(
    "data/raw/ngsim/US-101-LosAngeles-CA/us-101-vehicle-trajectory-data/vehicle-trajectory-data"
)
DEFAULT_OUTPUT_CSV = Path("data/processed/us101_trajectories.csv")
DEFAULT_REPORT_PATH = Path("data/processed/data_quality_report.txt")

TARGET_FILES: list[tuple[str, str]] = [
    ("0750am-0805am", "trajectories-0750am-0805am.csv"),
    ("0805am-0820am", "trajectories-0805am-0820am.csv"),
    ("0820am-0835am", "trajectories-0820am-0835am.csv"),
]

FT_TO_M = 0.3048


def locate_trajectory_files(input_dir: Path) -> list[tuple[str, Path]]:
    """Locate the three expected NGSIM US-101 CSV files under input_dir."""
    located: list[tuple[str, Path]] = []
    for period, filename in TARGET_FILES:
        direct_path = input_dir / period / filename
        if direct_path.is_file():
            located.append((period, direct_path))
            continue

        matches = list(input_dir.rglob(filename))
        if not matches:
            raise FileNotFoundError(
                f"Could not find '{filename}' under '{input_dir}'."
            )
        located.append((period, matches[0]))
    return located


def inspect_and_load_file(period: str, csv_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load a single NGSIM CSV file and compute per-file quality metrics."""
    header_df = pd.read_csv(csv_path, nrows=0)
    actual_columns = [col.strip() for col in header_df.columns.tolist()]
    schema_matches = actual_columns == EXPECTED_COLUMNS

    if not schema_matches:
        missing_cols = [c for c in EXPECTED_COLUMNS if c not in actual_columns]
        extra_cols = [c for c in actual_columns if c not in EXPECTED_COLUMNS]
        raise ValueError(
            f"Column mismatch in {csv_path}: missing={missing_cols}, extra={extra_cols}, "
            f"actual={actual_columns}"
        )

    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = actual_columns

    # Check non-numeric / invalid numeric values before coercion
    invalid_numeric_counts: dict[str, int] = {}
    inf_counts: dict[str, int] = {}
    for col in EXPECTED_COLUMNS:
        series = df[col]
        coerced = pd.to_numeric(series, errors="coerce")
        # Values that became NaN after coercion but were not originally NaN
        newly_null = int((coerced.isna() & series.notna()).sum())
        if newly_null > 0:
            invalid_numeric_counts[col] = newly_null
        df[col] = coerced
        inf_count = int(np.isinf(df[col].to_numpy(dtype=float, na_value=0.0)).sum())
        if inf_count > 0:
            inf_counts[col] = inf_count

    missing_counts = {
        col: int(cnt) for col, cnt in df[EXPECTED_COLUMNS].isna().sum().items() if cnt > 0
    }
    dup_vf = int(df.duplicated(subset=["Vehicle_ID", "Frame_ID"]).sum())

    df.insert(0, "Time_Period", period)

    stats = {
        "period": period,
        "path": str(csv_path),
        "records": int(len(df)),
        "vehicles": int(df["Vehicle_ID"].nunique(dropna=True)),
        "schema_matches": schema_matches,
        "missing_counts": missing_counts,
        "invalid_numeric_counts": invalid_numeric_counts,
        "inf_counts": inf_counts,
        "duplicate_vehicle_frame": dup_vf,
    }
    return df, stats


def summarize_series(series: pd.Series) -> dict[str, float]:
    """Compute descriptive statistics for a numeric series."""
    clean = series.dropna()
    return {
        "count": int(len(clean)),
        "min": float(clean.min()),
        "p01": float(clean.quantile(0.01)),
        "p05": float(clean.quantile(0.05)),
        "median": float(clean.median()),
        "mean": float(clean.mean()),
        "std": float(clean.std()),
        "p95": float(clean.quantile(0.95)),
        "p99": float(clean.quantile(0.99)),
        "max": float(clean.max()),
    }


def compute_domain_checks(df: pd.DataFrame) -> dict[str, int]:
    """Check numeric domain validity without mutating raw values."""
    return {
        "negative_v_Vel": int((df["v_Vel"] < 0).sum()),
        "zero_v_Vel": int((df["v_Vel"] == 0).sum()),
        "negative_v_Length": int((df["v_Length"] <= 0).sum()),
        "negative_v_Width": int((df["v_Width"] <= 0).sum()),
        "non_positive_Frame_ID": int((df["Frame_ID"] <= 0).sum()),
        "non_positive_Total_Frames": int((df["Total_Frames"] <= 0).sum()),
        "non_positive_Global_Time": int((df["Global_Time"] <= 0).sum()),
        "negative_Space_Hdwy": int((df["Space_Hdwy"] < 0).sum()),
        "negative_Time_Hdwy": int((df["Time_Hdwy"] < 0).sum()),
    }


def format_report(
    file_stats: list[dict],
    combined_df: pd.DataFrame,
    output_csv: Path,
) -> str:
    """Build the human-readable data quality report."""
    total_records = len(combined_df)
    unique_trajectories = int(
        combined_df.groupby(["Time_Period", "Vehicle_ID"]).ngroups
    )
    unique_raw_vehicle_ids = int(combined_df["Vehicle_ID"].nunique(dropna=True))

    dup_within_period = int(
        combined_df.duplicated(subset=["Time_Period", "Vehicle_ID", "Frame_ID"]).sum()
    )
    dup_global_vf = int(
        combined_df.duplicated(subset=["Vehicle_ID", "Frame_ID"]).sum()
    )

    combined_missing = {
        col: int(cnt)
        for col, cnt in combined_df[EXPECTED_COLUMNS].isna().sum().items()
        if cnt > 0
    }
    domain_checks = compute_domain_checks(combined_df)
    vel_stats = summarize_series(combined_df["v_Vel"])
    acc_stats = summarize_series(combined_df["v_Acc"])
    lane_counts = combined_df["Lane_ID"].value_counts().sort_index()
    vclass_counts = combined_df["v_Class"].value_counts().sort_index()

    lines: list[str] = [
        "=" * 78,
        "NGSIM US-101 TRAJECTORY DATA PREPARATION & QUALITY REPORT",
        "=" * 78,
        f"Generated (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"Combined Output : {output_csv.as_posix()}",
        "",
        "1. SOURCE FILES & COLUMN CONSISTENCY",
        "-" * 78,
        f"Expected Columns ({len(EXPECTED_COLUMNS)}): {', '.join(EXPECTED_COLUMNS)}",
        "All source files verified for exact column name and order consistency.",
        "",
    ]

    for st in file_stats:
        lines.extend(
            [
                f"  - Period: {st['period']}",
                f"    Path                    : {st['path']}",
                f"    Record Count            : {st['records']:,}",
                f"    Unique Vehicle_IDs      : {st['vehicles']:,}",
                f"    Schema Consistent       : {st['schema_matches']}",
                f"    Missing Values          : {st['missing_counts'] or 'None (0)'}",
                f"    Invalid Numeric Values  : {st['invalid_numeric_counts'] or 'None (0)'}",
                f"    Infinite Values         : {st['inf_counts'] or 'None (0)'}",
                f"    Duplicate (Veh, Frame)  : {st['duplicate_vehicle_frame']:,}",
                "",
            ]
        )

    lines.extend(
        [
            "2. COMBINED DATASET SUMMARY",
            "-" * 78,
            f"Total Records                     : {total_records:,}",
            f"Unique Vehicle Trajectories       : {unique_trajectories:,} (by Time_Period + Vehicle_ID)",
            f"Unique Raw Vehicle_IDs            : {unique_raw_vehicle_ids:,} (Vehicle_ID resets per period)",
            f"Combined Missing Values           : {combined_missing or 'None (0)'}",
            f"Duplicates (Period, Veh, Frame)   : {dup_within_period:,}",
            f"Duplicates (Veh, Frame) ignoring Period : {dup_global_vf:,}",
            "",
            "3. INVALID / DOMAIN NUMERIC CHECKS",
            "-" * 78,
        ]
    )
    for check_name, count in domain_checks.items():
        lines.append(f"  {check_name:<30}: {count:,}")

    lines.extend(
        [
            "",
            "4. SPEED (v_Vel) & ACCELERATION (v_Acc) SUMMARY",
            "-" * 78,
            "Note: NGSIM US-101 units are feet/second (ft/s) and feet/second^2 (ft/s^2).",
            "",
            "  v_Vel (ft/s):",
            f"    Min / Max    : {vel_stats['min']:.3f} / {vel_stats['max']:.3f} ft/s "
            f"({vel_stats['min'] * FT_TO_M * 3.6:.2f} / {vel_stats['max'] * FT_TO_M * 3.6:.2f} km/h)",
            f"    Mean / Std   : {vel_stats['mean']:.3f} / {vel_stats['std']:.3f} ft/s "
            f"({vel_stats['mean'] * FT_TO_M * 3.6:.2f} km/h mean)",
            f"    Median       : {vel_stats['median']:.3f} ft/s "
            f"({vel_stats['median'] * FT_TO_M * 3.6:.2f} km/h)",
            f"    P01 / P05    : {vel_stats['p01']:.3f} / {vel_stats['p05']:.3f} ft/s",
            f"    P95 / P99    : {vel_stats['p95']:.3f} / {vel_stats['p99']:.3f} ft/s",
            "",
            "  v_Acc (ft/s^2):",
            f"    Min / Max    : {acc_stats['min']:.3f} / {acc_stats['max']:.3f} ft/s^2 "
            f"({acc_stats['min'] * FT_TO_M:.3f} / {acc_stats['max'] * FT_TO_M:.3f} m/s^2)",
            f"    Mean / Std   : {acc_stats['mean']:.3f} / {acc_stats['std']:.3f} ft/s^2",
            f"    Median       : {acc_stats['median']:.3f} ft/s^2",
            f"    P01 / P05    : {acc_stats['p01']:.3f} / {acc_stats['p05']:.3f} ft/s^2",
            f"    P95 / P99    : {acc_stats['p95']:.3f} / {acc_stats['p99']:.3f} ft/s^2",
            "",
            "5. LANE_ID & VEHICLE CLASS DISTRIBUTION",
            "-" * 78,
            "  Lane_ID counts:",
        ]
    )
    for lane_id, cnt in lane_counts.items():
        lines.append(f"    Lane {int(lane_id):>2}: {int(cnt):,}")
    lines.append("  v_Class counts (1=Motorcycle, 2=Auto, 3=Truck):")
    for v_cls, cnt in vclass_counts.items():
        lines.append(f"    Class {int(v_cls)}: {int(cnt):,}")

    lines.extend(
        [
            "",
            "6. CONSTRAINTS & LIMITATIONS FOR HIGHWAY vs SERVICE ROAD CLASSIFICATION",
            "-" * 78,
            "  1. Coordinate System: Global_X and Global_Y are projected State Plane",
            "     coordinates (California Zone 5, NAD83, US Survey Feet) -- NOT WGS-84",
            "     latitude/longitude. No GPS coordinates were fabricated.",
            "  2. No Facility Labels: NGSIM US-101 captures a ~640 m (2,100 ft) freeway",
            "     mainline section with an auxiliary lane and on/off-ramps (Lanes 1-8).",
            "     It does NOT include a parallel frontage/service road.",
            "  3. No Heuristic Labeling: Highway vs service-road labels were NOT",
            "     assigned from speed or Lane_ID, as slow freeway congestion and",
            "     high-speed service roads overlap significantly.",
            "  4. Sensor Modality Gap: NGSIM trajectories are extracted from overhead",
            "     video cameras at 10 Hz, not GNSS receivers; they lack GNSS noise,",
            "     multipath, HDOP, and variable sampling characteristics.",
            "  5. Known NGSIM Noise: Raw NGSIM speed/acceleration values exhibit",
            "     measurement differentiation noise and occasional trajectory artifacts.",
            "  6. Vehicle_ID Scope: Vehicle_ID resets in each 15-minute file, so",
            "     Time_Period was added to uniquely identify each vehicle trajectory.",
            "=" * 78,
        ]
    )
    return "\n".join(lines) + "\n"


def prepare_us101_dataset(
    input_dir: Path,
    output_csv: Path,
    report_path: Path,
) -> None:
    """Run the full NGSIM US-101 preparation and audit pipeline."""
    located_files = locate_trajectory_files(input_dir)

    dataframes: list[pd.DataFrame] = []
    file_stats: list[dict] = []

    for period, csv_path in located_files:
        print(f"Loading {period}: {csv_path}")
        df, stats = inspect_and_load_file(period, csv_path)
        dataframes.append(df)
        file_stats.append(stats)

    combined_df = pd.concat(dataframes, ignore_index=True)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    combined_df.to_csv(output_csv, index=False)
    report_text = format_report(file_stats, combined_df, output_csv)
    report_path.write_text(report_text, encoding="utf-8")

    print(f"Saved combined dataset ({len(combined_df):,} rows) -> {output_csv}")
    print(f"Saved data quality report -> {report_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare and audit the NGSIM US-101 trajectory dataset."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing the NGSIM US-101 trajectory CSV files.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Output path for the combined CSV dataset.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Output path for the data quality report.",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    prepare_us101_dataset(
        input_dir=args.input_dir,
        output_csv=args.output_csv,
        report_path=args.report_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
