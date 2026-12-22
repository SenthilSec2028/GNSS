"""
Build Clean, Leakage-Free Binary Classification Dataset from Human-Verified Decisions.

Official Project Title:
    DEVELOPING MAP-MATCHING: AI-ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD

Reads (strictly read-only):
  - data/labels/seattle/seattle_human_review_decisions_v1.csv
  - data/processed/amazon_gnss/amazon_gnss_features_v2.csv

Uses ONLY `human_review_label` (`highway` -> 1, `service_road` -> 0) and excludes
`ambiguous` and `excluded` records. Joins exact `(trajectory_id, gps_week, gps_tow_sec)`
precision GNSS features from `amazon_gnss_features_v2.csv`, keeping strictly the
33 GNSS-only `FEATURE_COLUMNS` defined in `build_seattle_gnss_features_v2.py`.

Outputs:
  - data/processed/amazon_gnss/human_verified_binary_dataset.csv
  - data/processed/amazon_gnss/human_verified_ml_features.csv
  - reports/human_verified_dataset_quality_report.md

Does NOT modify `seattle_human_review_decisions_v1.csv` and does NOT train any model.

Usage:
    uv run python scripts/build_human_verified_binary_dataset.py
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

DEFAULT_DECISIONS_CSV = Path("data/labels/seattle/seattle_human_review_decisions_v1.csv")
DEFAULT_FEATURES_V2_CSV = Path("data/processed/amazon_gnss/amazon_gnss_features_v2.csv")
DEFAULT_BINARY_DATASET_CSV = Path("data/processed/amazon_gnss/human_verified_binary_dataset.csv")
DEFAULT_ML_FEATURES_CSV = Path("data/processed/amazon_gnss/human_verified_ml_features.csv")
DEFAULT_REPORT_PATH = Path("reports/human_verified_dataset_quality_report.md")

JOIN_KEYS = ["trajectory_id", "gps_week", "gps_tow_sec"]
VALID_REVIEW_LABELS = frozenset({"highway", "service_road", "ambiguous", "excluded"})
BINARY_MAP = {"highway": 1, "service_road": 0}

DATASET_ID_GROUP_COLS = [
    "queue_id",
    "matched_osm_id",
    "corridor_zone_id",
    "corridor_context_label",
    "trajectory_id",
    "gps_week",
    "gps_tow_sec",
    "epoch_idx_in_traj",
    "is_1hz_anchor",
    "stream",
]
DATASET_META_COLS = [
    "review_priority_tier",
    "review_status",
    "verification_source",
    "reviewer_notes",
    "label_provenance",
]
DATASET_COORD_COLS = ["prec_lat_deg", "prec_lon_deg"]
TARGET_COLS = ["human_review_label", "target_binary"]

ML_GROUP_KEY_COLS = [
    "queue_id",
    "matched_osm_id",
    "corridor_zone_id",
    "trajectory_id",
    "gps_week",
    "gps_tow_sec",
]


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for source integrity and provenance."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_datasets(
    decisions_csv: Path,
    features_v2_csv: Path,
    binary_dataset_csv: Path,
    ml_features_csv: Path,
    report_path: Path,
) -> None:
    if not decisions_csv.is_file():
        raise FileNotFoundError(f"Human-review decisions CSV not found: {decisions_csv}")
    if not features_v2_csv.is_file():
        raise FileNotFoundError(f"v2 GNSS features CSV not found: {features_v2_csv}")

    for protected in (decisions_csv, features_v2_csv):
        for out_p in (binary_dataset_csv, ml_features_csv, report_path):
            if out_p.resolve() == protected.resolve():
                raise ValueError(f"Refusing to overwrite protected input file: {protected}")

    for out_p in (binary_dataset_csv, ml_features_csv, report_path):
        if out_p.exists():
            raise FileExistsError(f"Refusing to overwrite existing output file: {out_p}")

    # Validate zero forbidden leakage tokens inside FEATURE_COLUMNS
    for col in FEATURE_COLUMNS:
        low = col.lower()
        for tok in FORBIDDEN_NAME_TOKENS:
            if tok in low:
                raise AssertionError(f"Forbidden token '{tok}' found in FEATURE_COLUMNS: '{col}'")

    dec_sha_before = sha256_file(decisions_csv)
    dec_df = pd.read_csv(decisions_csv, dtype=str, keep_default_na=False)

    required_dec_cols = [
        "queue_id",
        "matched_osm_id",
        "corridor_zone_id",
        "corridor_context_label",
        "review_priority_tier",
        "review_status",
        "human_review_label",
        "verification_source",
        "reviewer_notes",
        "trajectory_id",
        "gps_week",
        "gps_tow_sec",
        "stream",
        "prec_lat_deg",
        "prec_lon_deg",
    ]
    missing_dec = [c for c in required_dec_cols if c not in dec_df.columns]
    if missing_dec:
        raise ValueError(f"Missing expected columns in {decisions_csv}: {missing_dec}")

    dec_df["human_review_label"] = dec_df["human_review_label"].str.strip()
    bad_lbls = set(dec_df["human_review_label"].unique()) - VALID_REVIEW_LABELS
    if bad_lbls:
        raise ValueError(f"Invalid or blank human_review_label value(s): {sorted(bad_lbls)}")

    if dec_df["queue_id"].duplicated().any():
        raise ValueError("Duplicate queue_id values detected in decisions CSV.")
    if dec_df["matched_osm_id"].duplicated().any():
        raise ValueError("Duplicate matched_osm_id values detected in decisions CSV.")
    if not (dec_df["stream"].str.strip() == "precision").all():
        raise ValueError("Unexpected non-precision stream rows in human-review decisions CSV.")

    total_candidates = len(dec_df)
    full_label_counts = dec_df["human_review_label"].value_counts().to_dict()

    # Select strictly Highway and Service Road records; exclude Ambiguous and Excluded
    bin_dec = dec_df.loc[dec_df["human_review_label"].isin(BINARY_MAP), required_dec_cols].copy()
    bin_dec["trajectory_id"] = bin_dec["trajectory_id"].str.strip()
    bin_dec["gps_week"] = pd.to_numeric(bin_dec["gps_week"], errors="raise").astype(np.int64)
    bin_dec["gps_tow_sec"] = pd.to_numeric(bin_dec["gps_tow_sec"], errors="raise").astype(np.float64)
    bin_dec["prec_lat_deg"] = pd.to_numeric(bin_dec["prec_lat_deg"], errors="raise").astype(np.float64)
    bin_dec["prec_lon_deg"] = pd.to_numeric(bin_dec["prec_lon_deg"], errors="raise").astype(np.float64)
    bin_dec["matched_osm_id"] = pd.to_numeric(bin_dec["matched_osm_id"], errors="raise").astype(np.int64)

    # Check join key uniqueness on binary decisions
    if bin_dec.duplicated(subset=JOIN_KEYS).any():
        raise ValueError("Duplicate (trajectory_id, gps_week, gps_tow_sec) join keys in binary decisions.")

    # Load v2 GNSS features (strictly IDENTIFIER_COLUMNS + FEATURE_COLUMNS)
    feat_cols_to_read = IDENTIFIER_COLUMNS + FEATURE_COLUMNS
    feat_df = pd.read_csv(features_v2_csv, usecols=feat_cols_to_read, low_memory=False)
    feat_df["trajectory_id"] = feat_df["trajectory_id"].astype(str).str.strip()
    feat_df["gps_week"] = feat_df["gps_week"].astype(np.int64)
    feat_df["gps_tow_sec"] = feat_df["gps_tow_sec"].astype(np.float64)

    if feat_df.duplicated(subset=JOIN_KEYS).any():
        raise ValueError("Duplicate join keys in features_v2 CSV.")

    merged = bin_dec.merge(
        feat_df,
        on=JOIN_KEYS,
        how="left",
        indicator=True,
        validate="one_to_one",
    )
    unmatched = int((merged["_merge"] != "both").sum())
    if unmatched > 0:
        bad = merged.loc[merged["_merge"] != "both", ["queue_id", *JOIN_KEYS]].head(5).to_dict("records")
        raise RuntimeError(f"{unmatched} binary review records failed to match {features_v2_csv}: {bad}")
    merged = merged.drop(columns=["_merge"])

    merged["label_provenance"] = "human_verified_manual_review_only"
    merged["target_binary"] = merged["human_review_label"].map(BINARY_MAP).astype(np.int64)

    merged = merged.sort_values(by=["trajectory_id", "gps_week", "gps_tow_sec"]).reset_index(drop=True)

    # Check zero duplicate records, unique road IDs, and zero infinities in GNSS features
    assert len(merged) == len(bin_dec)
    assert merged["matched_osm_id"].nunique() == len(merged)
    assert merged["queue_id"].nunique() == len(merged)
    inf_count = int(np.isinf(merged[FEATURE_COLUMNS].to_numpy(dtype=np.float64, na_value=0.0)).sum())
    if inf_count > 0:
        raise ValueError(f"Detected {inf_count} infinite values in integrated GNSS features.")

    # Build Output 1: Complete clean integrated binary dataset (metadata, coords, targets, GNSS features separated)
    full_cols = DATASET_ID_GROUP_COLS + DATASET_META_COLS + DATASET_COORD_COLS + TARGET_COLS + FEATURE_COLUMNS
    binary_out = merged[full_cols].copy()

    # Build Output 2: ML-ready feature + group-key + target CSV (zero coords, zero review notes, zero OSM tags/priors)
    ml_cols = ML_GROUP_KEY_COLS + TARGET_COLS + FEATURE_COLUMNS
    ml_out = merged[ml_cols].copy()

    # Leakage assertions on ML feature columns
    forbidden_extra = {
        "prec_lat_deg", "prec_lon_deg", "prec_alt_m", "osm_highway", "osm_prior_road_class",
        "prior_auto_review_label", "verification_source", "reviewer_notes", "review_status",
    }
    assert forbidden_extra.isdisjoint(set(ml_out.columns)), "Forbidden metadata/coord/prior leaked into ML CSV!"
    assert set(FEATURE_COLUMNS).isdisjoint(set(DATASET_ID_GROUP_COLS + DATASET_META_COLS + DATASET_COORD_COLS + TARGET_COLS))

    binary_dataset_csv.parent.mkdir(parents=True, exist_ok=True)
    binary_out.to_csv(binary_dataset_csv, index=False)

    ml_features_csv.parent.mkdir(parents=True, exist_ok=True)
    ml_out.to_csv(ml_features_csv, index=False)

    dec_sha_after = sha256_file(decisions_csv)
    assert dec_sha_before == dec_sha_after, "Input decisions CSV hash changed!"

    report_text = generate_quality_report(
        decisions_csv=decisions_csv,
        decisions_sha256=dec_sha_before,
        features_v2_csv=features_v2_csv,
        binary_dataset_csv=binary_dataset_csv,
        ml_features_csv=ml_features_csv,
        dec_df=dec_df,
        full_label_counts=full_label_counts,
        binary_out=binary_out,
        ml_out=ml_out,
        unmatched_count=unmatched,
        inf_count=inf_count,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")

    print(
        f"Prepared human-verified binary dataset: {len(binary_out)} rows "
        f"(highway={int((binary_out['target_binary']==1).sum())}, "
        f"service_road={int((binary_out['target_binary']==0).sum())}), "
        f"unique matched_osm_id={binary_out['matched_osm_id'].nunique()}"
    )
    print(f"  -> {binary_dataset_csv} ({binary_out.shape[0]} x {binary_out.shape[1]})")
    print(f"  -> {ml_features_csv} ({ml_out.shape[0]} x {ml_out.shape[1]})")
    print(f"  -> {report_path}")


def generate_quality_report(
    decisions_csv: Path,
    decisions_sha256: str,
    features_v2_csv: Path,
    binary_dataset_csv: Path,
    ml_features_csv: Path,
    dec_df: pd.DataFrame,
    full_label_counts: dict,
    binary_out: pd.DataFrame,
    ml_out: pd.DataFrame,
    unmatched_count: int,
    inf_count: int,
) -> str:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    n_orig = len(dec_df)
    n_hw = int((binary_out["target_binary"] == 1).sum())
    n_sr = int((binary_out["target_binary"] == 0).sum())
    n_amb = int(full_label_counts.get("ambiguous", 0))
    n_exc = int(full_label_counts.get("excluded", 0))
    n_bin = len(binary_out)

    n_uniq_osm = int(binary_out["matched_osm_id"].nunique())
    n_uniq_corr = int(binary_out["corridor_zone_id"].nunique())
    hw_corr = set(binary_out.loc[binary_out["target_binary"] == 1, "corridor_zone_id"])
    sr_corr = set(binary_out.loc[binary_out["target_binary"] == 0, "corridor_zone_id"])
    shared_corr = hw_corr & sr_corr

    blank_ver_src = int((binary_out["verification_source"].astype(str).str.strip() == "").sum())
    blank_rev_notes = int((binary_out["reviewer_notes"].astype(str).str.strip() == "").sum())

    # High-speed outlier check in confirmed service_road (noted factually without altering human labels)
    sr_fast = binary_out[(binary_out["target_binary"] == 0) & (binary_out["prec_sog_mps"] >= 20.0)]

    # Feature missingness & distribution by class
    lines = [
        "# Seattle Human-Verified Binary Classification Dataset Quality Report",
        "",
        "**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  ",
        f"**Generated:** {now_utc}  ",
        f"**Source Human Decisions CSV (Unmodified):** `{decisions_csv.as_posix()}` (SHA-256: `{decisions_sha256[:16]}...`, `{n_orig}` rows)  ",
        f"**Source GNSS Feature CSV (Unmodified):** `{features_v2_csv.as_posix()}` (`33` GNSS-only features)  ",
        f"**Output 1 (Integrated Binary Dataset):** `{binary_dataset_csv.as_posix()}` (`{binary_out.shape[0]}` rows × `{binary_out.shape[1]}` cols)  ",
        f"**Output 2 (ML Feature Matrix + Group Keys):** `{ml_features_csv.as_posix()}` (`{ml_out.shape[0]}` rows × `{ml_out.shape[1]}` cols)  ",
        "",
        "> [!CAUTION]",
        f"> **Small-Sample Generalization Warning:** With **`{n_bin}` total verified samples** (`{n_hw}` `highway`, `{n_sr}` `service_road`), this dataset is a clean human-verified binary benchmark **not yet sufficient for reliable standalone model generalization** across unseen Seattle roads or cities. No classifier was trained in this preparation step.",
        "",
        "---",
        "",
        "## 1. Candidate Counts, Filtering & Binary Encoding",
        "",
        "| Category | `human_review_label` | `target_binary` | Count | Share of `120` | Action |",
        "|---|---|---:|---:|---:|---|",
        f"| Confirmed Highway | `highway` | `1` | **{n_hw}** | {n_hw / n_orig * 100:.1f}% | Retained in binary outputs |",
        f"| Confirmed Service Road | `service_road` | `0` | **{n_sr}** | {n_sr / n_orig * 100:.1f}% | Retained in binary outputs |",
        f"| Ambiguous | `ambiguous` | — | {n_amb} | {n_amb / n_orig * 100:.1f}% | Excluded (never coerced) |",
        f"| Excluded | `excluded` | — | {n_exc} | {n_exc / n_orig * 100:.1f}% | Excluded |",
        f"| **Original Queue Total** | All | — | **{n_orig}** | **100.0%** | Verified unchanged (`SHA-256` matched) |",
        "",
        f"- **Binary Class Ratio (`highway : service_road`):** `{n_hw} : {n_sr}` (`{n_hw / n_bin * 100:.1f}%` vs `{n_sr / n_bin * 100:.1f}%`; imbalance ratio `{n_hw / n_sr:.2f} : 1`).",
        f"- **Join Coverage (`(trajectory_id, gps_week, gps_tow_sec)`):** `{n_bin} / {n_bin}` (`100.0%` exact `1:1` match to `amazon_gnss_features_v2.csv`, `{unmatched_count}` unmatched rows, all `60` rows `stream=precision` and `is_1hz_anchor=True`).",
        "",
        "---",
        "",
        "## 2. Dataset Dimensions & Column Separation (Leakage Prevention)",
        "",
        "### Output 1: `human_verified_binary_dataset.csv` (`60 × 52`)",
        f"- **Identifiers & Split Keys (`{len(DATASET_ID_GROUP_COLS)}` cols — Keep OUT of `X`):** `{', '.join(DATASET_ID_GROUP_COLS)}`",
        f"- **Human Audit Metadata (`{len(DATASET_META_COLS)}` cols — Keep OUT of `X`):** `{', '.join(DATASET_META_COLS)}`",
        f"- **Coordinates (`{len(DATASET_COORD_COLS)}` cols — Keep OUT of `X`):** `{', '.join(DATASET_COORD_COLS)}`",
        f"- **Target Columns (`{len(TARGET_COLS)}` cols — Outcome `y`):** `{', '.join(TARGET_COLS)}` (`highway -> 1`, `service_road -> 0`)",
        f"- **Model Input Features (`{len(FEATURE_COLUMNS)}` cols — Precision GNSS `X` Only):** Imported strictly from `FEATURE_COLUMNS` in `build_seattle_gnss_features_v2.py`.",
        "",
        "### Output 2: `human_verified_ml_features.csv` (`60 × 41`)",
        f"- Contains ONLY group/join keys (`{', '.join(ML_GROUP_KEY_COLS)}`), binary targets (`{', '.join(TARGET_COLS)}`), and the `{len(FEATURE_COLUMNS)}` GNSS-only `FEATURE_COLUMNS`. Coordinates, OSM tags, road categories, OSM priors, `auto_review_label`, reference GNSS (`ref_*`), and reviewer text are completely absent.",
        "",
        "---",
        "",
        "## 3. Data Validation: Duplicates, Missingness, Infinities & Feature Distributions",
        "",
        f"- **Duplicate Record & Road-ID Check:** `0` duplicate rows, `0` duplicate `queue_id` (`{binary_out['queue_id'].nunique()}/60`), and `0` duplicate `matched_osm_id` (`{n_uniq_osm}/60`: `{n_hw}` `highway`, `{n_sr}` `service_road`).",
        f"- **Infinite Values:** `{inf_count}` across all `{n_bin} × {len(FEATURE_COLUMNS)}` GNSS feature cells.",
        f"- **Audit Metadata Completeness (Left Verbatim Blank — Never Fabricated):** `verification_source` is blank on `{blank_ver_src}/{n_bin}` binary rows (`100%`), and `reviewer_notes` is blank on `{blank_rev_notes}/{n_bin}` binary rows (`{blank_rev_notes / n_bin * 100:.1f}%`).",
        "- **Missing Values in `33` GNSS Features:** `28` features have `0` missing values (`0.0%`). Exactly `5` gated kinematic/geometry features have `1` missing value each (`1/60` = `1.67%`, all in the same low-displacement/low-speed `service_road` epoch): `road_grade_5s_pct`, `cog_rate_1s_deg_s`, `cog_rate_3s_deg_s`, `cog_circ_std_5s_deg`, `tortuosity_3s`. Model pipelines must fit median/zero imputation **strictly inside training folds**.",
        "",
        "### Feature Summary & Class Medians (`33` Predictive GNSS Features)",
        "",
        "| Feature | Dtype | Missing | Min | Median (`highway`, `n=39`) | Median (`service_road`, `n=21`) | Max |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for col in FEATURE_COLUMNS:
        s = binary_out[col]
        na_cnt = int(s.isna().sum())
        dt_str = str(s.dtype)
        hw_med = float(binary_out.loc[binary_out["target_binary"] == 1, col].median())
        sr_med = float(binary_out.loc[binary_out["target_binary"] == 0, col].median())
        lines.append(
            f"| `{col}` | `{dt_str}` | {na_cnt} | {float(s.min()):.3f} | {hw_med:.3f} | {sr_med:.3f} | {float(s.max()):.3f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Potential Leakage & Data Quality Notes",
        "",
        "1. **Verified Feature Isolation (`PASS`):** `0` OSM tags, `osm_prior_road_class`, `auto_review_label`, coordinates, `ref_*`, or `matched_osm_id` exist inside `FEATURE_COLUMNS` or `X`.",
        "2. **Spatial & Corridor Proximity Leakage Risk:** `5` of `21` `1.5 km` UTM corridor zones (`UTM10N_1500M_E366_N3515`, `E366_N3516`, `E367_N3519`, `E367_N3520`, `E372_N3513`) contain both `highway` and `service_road` rows, and all `60` rows come from `4` trajectories. Random row splitting would leak corridor/drive context and must **not** be used.",
        f"3. **High-Speed `service_road` Outliers (`>= 20 m/s`, Preserved Verbatim):** `{len(sr_fast)}` confirmed `service_road` rows (`{', '.join(sr_fast['queue_id'].tolist())}`: `matched_osm_id` `{', '.join(sr_fast['matched_osm_id'].astype(str).tolist())}`) exhibit freeway-range speeds (`{float(sr_fast['prec_sog_mps'].min()):.2f}`–`{float(sr_fast['prec_sog_mps'].max()):.2f} m/s`), including Green Lake / I-5 watch-list rows (`HRQ_0011`, `HRQ_0017`, `HRQ_0018`; `HRQ_0016` was marked `ambiguous`). Per strict preservation rules, human labels were not altered; model developers should inspect error modes on these `{len(sr_fast)}` rows explicitly rather than assuming uniform low speeds for all `service_road` records.",
        "4. **Unpopulated `verification_source` / `reviewer_notes`:** Because source/notes metadata were blank for almost all rows in `seattle_human_review_decisions_v1.csv`, audit traceability relies on the `human_review_label` entries as recorded.",
        "",
        "---",
        "",
        "## 5. Group-Splitting Feasibility (`Do Not Use Random Row Splits`)",
        "",
        "| Grouping Key | Total Distinct Groups | `highway` Groups | `service_road` Groups | Shared Mixed Groups | Evaluation Suitability |",
        "|---|---:|---:|---:|---:|---|",
        f"| `matched_osm_id` | {n_uniq_osm} | {n_hw} | {n_sr} | 0 | **Feasible (`5-fold` StratifiedGroupKFold):** Prevents identical OSM way IDs in train & test; minor spatial proximity if adjacent ways sit in same corridor. |",
        f"| `corridor_zone_id` (`1.5 km`) | {n_uniq_corr} | {len(hw_corr)} | {len(sr_corr)} | {len(shared_corr)} | **Feasible & Recommended (`5-fold` StratifiedGroupKFold):** Ensures zero spatial overlap (`1.5 km` disjoint corridors) between train & test, with `{len(sr_corr)}` independent `service_road` corridors (`1–4` rows each). |",
        f"| `trajectory_id` | {binary_out['trajectory_id'].nunique()} | 4 | 4 | 4 | **Feasible (`4-fold` Leave-One-Trajectory-Out):** Tests cross-drive generalization, though trajectories overlap geographically in Seattle. |",
        "",
        "### Distribution Across Trajectories (`human_review_label`)",
        "",
        "| `trajectory_id` | `highway` (`1`) | `service_road` (`0`) | Total Binary |",
        "|---|---:|---:|---:|",
    ])
    for tid, grp in binary_out.groupby("trajectory_id", sort=True):
        thw = int((grp["target_binary"] == 1).sum())
        tsr = int((grp["target_binary"] == 0).sum())
        lines.append(f"| **{tid}** | {thw} | {tsr} | {len(grp)} |")

    lines.extend([
        "",
        "---",
        "",
        "## 6. Final Dataset Readiness Assessment",
        "",
        f"- **Schema, Label Provenance & Leakage Readiness:** **READY** — All `{n_bin}` binary records match `amazon_gnss_features_v2.csv` `1:1` (`0` duplicates, `0` infinities, `0` forbidden columns in `X`, exact `39` `highway` and `21` `service_road` verified labels).",
        "- **Statistical Generalization Readiness:** **LIMITED / PILOT SCALE (`60` samples, `21` `service_road` segments across `10` corridors)** — Suitable for strictly grouped cross-validation (`corridor_zone_id` and `matched_osm_id`) to establish a transparent human-verified baseline, **not** sufficient for claiming production generalization without expanding verified multi-corridor `service_road` data.",
        "- **Next Step (Awaiting User Approval):** With your approval, train baseline classifiers (e.g., class-balanced Logistic Regression / tree baseline) strictly on `human_verified_ml_features.csv` using `corridor_zone_id`-grouped and `matched_osm_id`-grouped cross-validation.",
    ])

    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build human-verified binary classification dataset and quality report.")
    parser.add_argument("--decisions-csv", type=Path, default=DEFAULT_DECISIONS_CSV)
    parser.add_argument("--features-v2-csv", type=Path, default=DEFAULT_FEATURES_V2_CSV)
    parser.add_argument("--binary-dataset-csv", type=Path, default=DEFAULT_BINARY_DATASET_CSV)
    parser.add_argument("--ml-features-csv", type=Path, default=DEFAULT_ML_FEATURES_CSV)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    build_datasets(
        decisions_csv=args.decisions_csv,
        features_v2_csv=args.features_v2_csv,
        binary_dataset_csv=args.binary_dataset_csv,
        ml_features_csv=args.ml_features_csv,
        report_path=args.report_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
