"""
Prepare Binary Highway-vs-Service-Road Training Candidates for Seattle GNSS.

Reads a completed manual-review CSV and joins ONLY its verified `human_review_label`
values to `data/processed/amazon_gnss/amazon_gnss_features_v2.csv` using the exact
`(trajectory_id, gps_week, gps_tow_sec)` key on `stream=precision` rows.

Strict Leakage & Quality Guarantees:
  - Uses ONLY `human_review_label` (`highway`, `service_road`, `ambiguous`).
  - Never uses `prior_road_class`, `auto_review_label`, OSM tags, map-matching
    outputs, coordinates, attitude, reference GNSS (`ref_*`), or flags as
    targets or predictive features.
  - Stops immediately without writing outputs if ANY row in the review CSV has
    a blank `human_review_label` or an invalid label, or if `stream=precision`
    contains duplicate or unmatched join keys.
  - Excludes `ambiguous` rows from the binary candidate dataset while reporting
    their counts.
  - Refuses to overwrite any existing output CSV or report file.

Usage:
    uv run python scripts/prepare_seattle_training_data.py ^
        --review-csv data/labels/seattle/amazon_gnss_manual_review_sample_v2_reviewed.csv
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_seattle_gnss_features_v2 import (  # noqa: E402
    FEATURE_COLUMNS,
    FORBIDDEN_NAME_TOKENS,
    IDENTIFIER_COLUMNS,
)

DEFAULT_FEATURES_CSV = Path("data/processed/amazon_gnss/amazon_gnss_features_v2.csv")
DEFAULT_OUTPUT_CSV = Path("data/processed/amazon_gnss/seattle_training_candidates_v2.csv")
DEFAULT_REPORT_PATH = Path("reports/seattle_training_candidates_v2_report.md")

JOIN_KEY_COLUMNS: list[str] = ["trajectory_id", "gps_week", "gps_tow_sec"]
REQUIRED_REVIEW_COLUMNS: list[str] = [*JOIN_KEY_COLUMNS, "stream", "human_review_label"]
VALID_HUMAN_LABELS: frozenset[str] = frozenset({"highway", "service_road", "ambiguous"})
BINARY_LABELS: tuple[str, str] = ("highway", "service_road")

CANDIDATE_METADATA_COLUMNS: list[str] = [
    "review_id",
    "trajectory_id",
    "gps_week",
    "gps_tow_sec",
    "epoch_idx_in_traj",
    "is_1hz_anchor",
    "stream",
    "label_provenance",
]
TARGET_COLUMNS: list[str] = ["human_review_label", "target_highway"]


class PreparationError(ValueError):
    """Raised when manual-review validation, key joining, or file safety fails."""


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for provenance reporting."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_exact_join_keys(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    """Normalize and validate exact `(trajectory_id, gps_week, gps_tow_sec)` join keys."""
    out = df.copy()
    out["trajectory_id"] = out["trajectory_id"].astype(str).str.strip()
    if (out["trajectory_id"] == "").any():
        raise PreparationError(f"Blank `trajectory_id` found in {source_name}.")

    week_num = pd.to_numeric(out["gps_week"], errors="coerce")
    if week_num.isna().any() or not np.all(np.isfinite(week_num)) or not np.all(week_num == np.floor(week_num)):
        raise PreparationError(f"Invalid or non-integer `gps_week` values found in {source_name}.")
    out["gps_week"] = week_num.astype(np.int64)

    tow_num = pd.to_numeric(out["gps_tow_sec"], errors="coerce")
    if tow_num.isna().any() or not np.all(np.isfinite(tow_num)):
        raise PreparationError(f"Invalid or non-numeric `gps_tow_sec` values found in {source_name}.")
    out["gps_tow_sec"] = tow_num.astype(np.float64)
    return out


def load_and_validate_review_csv(review_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load manual-review CSV, verify zero blank/invalid labels, and return all + precision rows."""
    if not review_csv.is_file():
        raise FileNotFoundError(f"Manual-review CSV not found: {review_csv}")

    review_df = pd.read_csv(review_csv, dtype=str, keep_default_na=False)
    missing_cols = [c for c in REQUIRED_REVIEW_COLUMNS if c not in review_df.columns]
    if missing_cols:
        raise PreparationError(
            f"Manual-review CSV {review_csv} is missing required columns: {missing_cols}"
        )
    if len(review_df) == 0:
        raise PreparationError(f"Manual-review CSV {review_csv} contains 0 rows.")

    review_df["stream"] = review_df["stream"].str.strip()
    review_df["human_review_label"] = review_df["human_review_label"].str.strip()
    if "review_id" in review_df.columns:
        review_df["review_id"] = review_df["review_id"].str.strip()
    else:
        review_df["review_id"] = [f"ROW_{i + 1:04d}" for i in range(len(review_df))]

    blank_mask = review_df["human_review_label"] == ""
    if blank_mask.any():
        total_blank = int(blank_mask.sum())
        prec_blank = int((blank_mask & (review_df["stream"] == "precision")).sum())
        ref_blank = int((blank_mask & (review_df["stream"] == "reference")).sum())
        sample_ids = review_df.loc[blank_mask, "review_id"].head(5).tolist()
        raise PreparationError(
            "Manual review is required before preparing training data: "
            f"{total_blank}/{len(review_df)} rows in {review_csv} have blank `human_review_label` "
            f"(stream=precision blank: {prec_blank}, stream=reference blank: {ref_blank}; "
            f"example IDs: {sample_ids}). "
            "Complete human verification using docs/seattle_manual_review_guide.md; no output files were created."
        )

    invalid_mask = ~review_df["human_review_label"].isin(VALID_HUMAN_LABELS)
    if invalid_mask.any():
        bad_vals = sorted(review_df.loc[invalid_mask, "human_review_label"].unique().tolist())
        bad_ids = review_df.loc[invalid_mask, "review_id"].head(5).tolist()
        raise PreparationError(
            f"Invalid `human_review_label` value(s) {bad_vals} found at rows {bad_ids}. "
            f"Allowed values are strictly: {sorted(VALID_HUMAN_LABELS)}."
        )

    precision_df = review_df[review_df["stream"] == "precision"].copy()
    if len(precision_df) == 0:
        raise PreparationError(
            f"No rows with `stream=precision` found in {review_csv}; cannot join to precision GNSS features."
        )

    precision_df = parse_exact_join_keys(precision_df, str(review_csv))

    dup_mask = precision_df.duplicated(subset=JOIN_KEY_COLUMNS, keep=False)
    if dup_mask.any():
        dup_examples = precision_df.loc[dup_mask, ["review_id", *JOIN_KEY_COLUMNS]].head(5).to_dict("records")
        raise PreparationError(
            "Duplicate `(trajectory_id, gps_week, gps_tow_sec)` key(s) found among `stream=precision` "
            f"rows in {review_csv}: {dup_examples}"
        )

    # Retain strictly review identifiers + human_review_label; drop priors, auto labels, coords, OSM, flags
    precision_clean = precision_df[["review_id", *JOIN_KEY_COLUMNS, "stream", "human_review_label"]].copy()
    return review_df, precision_clean


def load_features_v2(features_csv: Path) -> pd.DataFrame:
    """Load `amazon_gnss_features_v2.csv`, validate schema, and verify no forbidden feature leakage."""
    if not features_csv.is_file():
        raise FileNotFoundError(f"Precision GNSS feature CSV not found: {features_csv}")

    expected_cols = IDENTIFIER_COLUMNS + FEATURE_COLUMNS
    header_cols = list(pd.read_csv(features_csv, nrows=0).columns)
    missing_feat_cols = [c for c in expected_cols if c not in header_cols]
    if missing_feat_cols:
        raise PreparationError(
            f"Feature CSV {features_csv} does not match expected v2 schema; missing: {missing_feat_cols}"
        )

    for col in FEATURE_COLUMNS:
        low = col.lower()
        for tok in FORBIDDEN_NAME_TOKENS:
            if tok in low:
                raise PreparationError(f"Forbidden token '{tok}' found in feature column '{col}'.")

    features_df = pd.read_csv(features_csv, usecols=expected_cols, low_memory=False)
    features_df = parse_exact_join_keys(features_df, str(features_csv))

    feat_dup_mask = features_df.duplicated(subset=JOIN_KEY_COLUMNS, keep=False)
    if feat_dup_mask.any():
        dup_examples = features_df.loc[feat_dup_mask, JOIN_KEY_COLUMNS].head(5).to_dict("records")
        raise PreparationError(
            f"Duplicate `(trajectory_id, gps_week, gps_tow_sec)` key(s) found in {features_csv}: {dup_examples}"
        )

    return features_df[expected_cols]


def validate_output_schema(columns: list[str]) -> None:
    """Confirm output CSV contains only declared metadata, binary targets, and v2 GNSS features."""
    expected = CANDIDATE_METADATA_COLUMNS + TARGET_COLUMNS + FEATURE_COLUMNS
    if columns != expected:
        raise PreparationError(f"Unexpected output schema mismatch: {columns}")
    for col in FEATURE_COLUMNS:
        low = col.lower()
        if any(tok in low for tok in FORBIDDEN_NAME_TOKENS):
            raise PreparationError(f"Forbidden feature column detected during output validation: '{col}'")


def format_report(
    review_csv: Path,
    features_csv: Path,
    output_csv: Path,
    all_review_df: pd.DataFrame,
    precision_joined_df: pd.DataFrame,
    candidate_df: pd.DataFrame,
) -> str:
    """Build markdown provenance, coverage, class-count, and feature-schema report."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    total_review = len(all_review_df)
    ref_count = int((all_review_df["stream"] != "precision").sum())
    prec_count = len(precision_joined_df)
    ambig_count = int((precision_joined_df["human_review_label"] == "ambiguous").sum())
    binary_count = len(candidate_df)
    hw_count = int((candidate_df["human_review_label"] == "highway").sum())
    sr_count = int((candidate_df["human_review_label"] == "service_road").sum())
    anchor_count = int(candidate_df["is_1hz_anchor"].sum())

    all_label_counts = all_review_df["human_review_label"].value_counts().to_dict()
    prec_label_counts = precision_joined_df["human_review_label"].value_counts().to_dict()

    lines = [
        "# Seattle Binary Training-Candidate Dataset Report (v2 Precision GNSS)",
        "",
        f"**Generated:** {now_utc}  ",
        f"**Source Manual-Review CSV:** `{review_csv.as_posix()}` (SHA-256: `{sha256_file(review_csv)[:16]}...`, `{total_review:,}` rows)  ",
        f"**Source Feature CSV (v2):** `{features_csv.as_posix()}` (SHA-256: `{sha256_file(features_csv)[:16]}...`)  ",
        f"**Output Candidate Dataset:** `{output_csv.as_posix()}` (`{binary_count:,}` rows × `{len(candidate_df.columns)}` cols)  ",
        "",
        "> **Label Provenance Guarantee:** Targets in this dataset come **exclusively** from `human_review_label` in the completed manual-review CSV. Automated imagery assessments (`auto_review_label`) and OSM map-matching priors (`prior_road_class`) are **not** verified ground truth and were excluded along with coordinates, reference GNSS (`ref_*`), OSM tags, map-matching fields, and review flags.",
        "",
        "---",
        "",
        "## 1. Join Coverage & Filtering Summary",
        "",
        "| Stage | Row Count | Notes |",
        "|---|---:|---|",
        f"| Total rows in manual-review CSV | {total_review:,} | All validated non-blank `human_review_label` |",
        f"| Non-precision rows excluded (`stream != precision`) | {ref_count:,} | Reference-stream rows not joined to precision GNSS features |",
        f"| Eligible `stream=precision` rows | {prec_count:,} | `0` duplicate keys on `(trajectory_id, gps_week, gps_tow_sec)` |",
        f"| Exact `(trajectory_id, gps_week, gps_tow_sec)` matches | {prec_count:,} | `100.00%` match coverage (`0` unmatched keys) |",
        f"| Excluded `ambiguous` precision rows | {ambig_count:,} | Excluded from binary `highway` vs. `service_road` target set |",
        f"| **Retained binary candidate rows** | **{binary_count:,}** | **`1 Hz` anchor rows: `{anchor_count:,}`** |",
        "",
        "---",
        "",
        "## 2. Class Counts (`human_review_label` Only)",
        "",
        "| Scope | `highway` | `service_road` | `ambiguous` | Total |",
        "|---|---:|---:|---:|---:|",
        f"| Full manual-review CSV (all streams) | {all_label_counts.get('highway', 0):,} | {all_label_counts.get('service_road', 0):,} | {all_label_counts.get('ambiguous', 0):,} | {total_review:,} |",
        f"| Joined `stream=precision` rows | {prec_label_counts.get('highway', 0):,} | {prec_label_counts.get('service_road', 0):,} | {prec_label_counts.get('ambiguous', 0):,} | {prec_count:,} |",
        f"| **Final binary candidate CSV (`target_highway`)** | **{hw_count:,}** (`1`) | **{sr_count:,}** (`0`) | *Excluded* | **{binary_count:,}** |",
        "",
        "### Candidate Counts by `trajectory_id` (Use for Grouped Evaluation)",
        "",
        "| `trajectory_id` | `highway` (`1`) | `service_road` (`0`) | Total Candidates |",
        "|---|---:|---:|---:|",
    ]

    for tid, grp in candidate_df.groupby("trajectory_id", sort=True):
        t_hw = int((grp["human_review_label"] == "highway").sum())
        t_sr = int((grp["human_review_label"] == "service_road").sum())
        lines.append(f"| **{tid}** | {t_hw:,} | {t_sr:,} | {len(grp):,} |")

    lines.extend([
        "",
        "> **Sampling & Splitting Caveat:** Rows originate from the stratified manual-review sample and do not represent dataset-wide Seattle road class prevalence. Keep identifiers out of `X` and evaluate models strictly with trajectory-grouped or contiguous-block splits.",
        "",
        "---",
        "",
        "## 3. Column Schema & Separation",
        "",
        f"### Metadata / Identifiers (`{len(CANDIDATE_METADATA_COLUMNS)}` columns — Keep OUT of Predictive `X`)",
        f"`{', '.join(CANDIDATE_METADATA_COLUMNS)}`",
        "",
        f"### Binary Target (`{len(TARGET_COLUMNS)}` columns — Outcome `y` Only)",
        f"`{', '.join(TARGET_COLUMNS)}` (`highway` -> `1`, `service_road` -> `0`)",
        "",
        f"### Predictive Precision GNSS Features (`{len(FEATURE_COLUMNS)}` columns from `build_seattle_gnss_features_v2.py`)",
        "",
        "| Feature Column | Missing in Candidates | Missing (%) |",
        "|---|---:|---:|",
    ])

    for col in FEATURE_COLUMNS:
        na_cnt = int(candidate_df[col].isna().sum())
        na_pct = na_cnt / binary_count * 100.0 if binary_count else 0.0
        lines.append(f"| `{col}` | {na_cnt:,} | {na_pct:.2f}% |")

    return "\n".join(lines) + "\n"


def prepare_training_candidates(
    review_csv: Path,
    features_csv: Path,
    output_csv: Path,
    report_path: Path,
) -> None:
    """Validate reviewed labels, join cleanly to v2 precision features, and save candidate artifacts."""
    if output_csv.exists():
        raise FileExistsError(f"Refusing to overwrite existing candidate CSV: {output_csv}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing report file: {report_path}")

    all_review_df, precision_review_df = load_and_validate_review_csv(review_csv)
    features_df = load_features_v2(features_csv)

    joined_df = precision_review_df.merge(
        features_df,
        on=JOIN_KEY_COLUMNS,
        how="left",
        indicator=True,
        validate="one_to_one",
    )

    unmatched_mask = joined_df["_merge"] != "both"
    if unmatched_mask.any():
        bad_keys = joined_df.loc[unmatched_mask, ["review_id", *JOIN_KEY_COLUMNS]].head(5).to_dict("records")
        raise PreparationError(
            f"{int(unmatched_mask.sum())} `stream=precision` row(s) did not match any row in {features_csv} "
            f"on exact `(trajectory_id, gps_week, gps_tow_sec)` key: {bad_keys}"
        )
    joined_df = joined_df.drop(columns=["_merge"])

    binary_df = joined_df[joined_df["human_review_label"].isin(BINARY_LABELS)].copy()
    if len(binary_df) == 0:
        raise PreparationError(
            f"All {len(joined_df)} matched `stream=precision` rows are labeled `ambiguous`; "
            "0 `highway` or `service_road` rows remain for binary candidate generation."
        )

    binary_df["label_provenance"] = "human_review_label_only"
    binary_df["target_highway"] = (binary_df["human_review_label"] == "highway").astype(np.int64)

    ordered_cols = CANDIDATE_METADATA_COLUMNS + TARGET_COLUMNS + FEATURE_COLUMNS
    candidate_df = binary_df[ordered_cols].sort_values(
        ["trajectory_id", "gps_week", "gps_tow_sec"]
    ).reset_index(drop=True)
    validate_output_schema(list(candidate_df.columns))

    # Re-check non-overwrite immediately prior to writing
    if output_csv.exists() or report_path.exists():
        raise FileExistsError("Target output or report file appeared prior to write; aborting.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    candidate_df.to_csv(output_csv, index=False)

    report_text = format_report(
        review_csv=review_csv,
        features_csv=features_csv,
        output_csv=output_csv,
        all_review_df=all_review_df,
        precision_joined_df=joined_df,
        candidate_df=candidate_df,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")

    print(
        f"Prepared {len(candidate_df):,} binary training candidates "
        f"(excluded {int((joined_df['human_review_label'] == 'ambiguous').sum()):,} ambiguous precision rows) -> {output_csv}"
    )
    print(f"Saved report -> {report_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare unlabeled-feature + human-verified Seattle binary training candidates."
    )
    parser.add_argument(
        "--review-csv",
        type=Path,
        required=True,
        help="Path to completed manual-review CSV containing filled `human_review_label` values.",
    )
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=DEFAULT_FEATURES_CSV,
        help=f"Path to v2 precision GNSS features CSV (default: {DEFAULT_FEATURES_CSV}).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"Path for new binary candidate CSV (default: {DEFAULT_OUTPUT_CSV}).",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"Path for new preparation report markdown (default: {DEFAULT_REPORT_PATH}).",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    try:
        prepare_training_candidates(
            review_csv=args.review_csv,
            features_csv=args.features_csv,
            output_csv=args.output_csv,
            report_path=args.report_path,
        )
    except (PreparationError, FileNotFoundError, FileExistsError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
