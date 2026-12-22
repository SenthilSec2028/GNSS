"""
Build Seattle Trajectory-Label Reference Table (v2 OSM-Derived Priors).

Joins:
  - data/processed/amazon_gnss/amazon_gnss_map_matched.csv (306,214 rows)
  - data/labels/seattle/seattle_roads_labeled_v2.geojson (41,552 features)
via:
  - ref_matched_osm_id -> osm_id
  - prec_matched_osm_id -> osm_id

Preserves all 306,214 rows and all 43 original columns (no filtering of ambiguous
or low-quality rows). Adds Reference & Precision v2 prior fields, explicit quality/
context flags, and a provenance marker clarifying these are OSM-derived priors,
NOT verified trajectory ground truth.

Outputs:
  - data/labels/seattle/amazon_gnss_trajectory_labels_v2.csv
  - reports/amazon_gnss_trajectory_labels_v2_report.md

Usage:
    uv run python scripts/build_seattle_trajectory_labels_v2.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import geopandas as gpd
import pandas as pd

DEFAULT_TRAJ_CSV = Path("data/processed/amazon_gnss/amazon_gnss_map_matched.csv")
DEFAULT_V2_GEOJSON = Path("data/labels/seattle/seattle_roads_labeled_v2.geojson")
DEFAULT_OUT_CSV = Path("data/labels/seattle/amazon_gnss_trajectory_labels_v2.csv")
DEFAULT_REPORT_PATH = Path("reports/amazon_gnss_trajectory_labels_v2_report.md")


def build_trajectory_labels(
    traj_path: Path,
    v2_path: Path,
    out_csv: Path,
) -> tuple[pd.DataFrame, dict]:
    """Join map-matched trajectory rows to v2 road priors and attach quality flags."""
    if not traj_path.is_file():
        raise FileNotFoundError(f"Trajectory CSV not found: {traj_path}")
    if not v2_path.is_file():
        raise FileNotFoundError(f"v2 GeoJSON not found: {v2_path}")

    for protected in (traj_path, v2_path):
        if out_csv.resolve() == protected.resolve():
            raise ValueError(f"Refusing to overwrite protected input file: {protected}")

    traj = pd.read_csv(traj_path, low_memory=False)
    v2 = gpd.read_file(v2_path)[["osm_id", "highway", "road_class", "label_rule", "label_reason"]]

    if v2["osm_id"].astype(str).nunique() != len(v2):
        raise ValueError("Duplicate osm_id values found in v2 GeoJSON; join would not be 1:1.")

    v2_lookup = v2.set_index(v2["osm_id"].astype(str))

    ref_ids = traj["ref_matched_osm_id"].astype(str)
    prec_ids = traj["prec_matched_osm_id"].astype(str)

    # Check join coverage
    ref_in_v2 = ref_ids.isin(v2_lookup.index)
    prec_in_v2 = prec_ids.isin(v2_lookup.index)
    ref_matched_count = int(ref_in_v2.sum())
    prec_matched_count = int(prec_in_v2.sum())

    out = traj.copy()

    # Reference v2 priors
    out["ref_v2_road_class"] = ref_ids.map(v2_lookup["road_class"])
    out["ref_v2_label_rule"] = ref_ids.map(v2_lookup["label_rule"])
    out["ref_v2_label_reason"] = ref_ids.map(v2_lookup["label_reason"])

    # Precision v2 priors
    out["prec_v2_road_class"] = prec_ids.map(v2_lookup["road_class"])
    out["prec_v2_label_rule"] = prec_ids.map(v2_lookup["label_rule"])
    out["prec_v2_label_reason"] = prec_ids.map(v2_lookup["label_reason"])

    # Highway consistency verification against joined GeoJSON
    ref_hwy_consistent = bool(
        (out.loc[ref_in_v2, "ref_matched_highway"].astype(str)
         == ref_ids[ref_in_v2].map(v2_lookup["highway"]).astype(str)).all()
    )
    prec_hwy_consistent = bool(
        (out.loc[prec_in_v2, "prec_matched_highway"].astype(str)
         == prec_ids[prec_in_v2].map(v2_lookup["highway"]).astype(str)).all()
    )

    # Disagreement, quality, and ramp flags
    out["flag_ref_prec_class_disagreement"] = (
        out["ref_v2_road_class"].astype(str) != out["prec_v2_road_class"].astype(str)
    )
    out["flag_ref_snap_gt_25m"] = out["ref_snap_dist_m"] > 25.0
    out["flag_prec_snap_gt_25m"] = out["prec_snap_dist_m"] > 25.0
    out["flag_ref_conf_lt_0_5"] = out["ref_conf_score"] < 0.5
    out["flag_prec_conf_lt_0_5"] = out["prec_conf_score"] < 0.5
    out["flag_ref_ambig_lt_2m"] = out["ref_ambiguity_m"] < 2.0
    out["flag_prec_ambig_lt_2m"] = out["prec_ambiguity_m"] < 2.0
    out["flag_ref_motorway_link"] = out["ref_matched_highway"].astype(str) == "motorway_link"
    out["flag_prec_motorway_link"] = out["prec_matched_highway"].astype(str) == "motorway_link"

    # Explicit provenance marker
    out["prior_provenance"] = "osm_v2_map_matched_prior_not_verified_ground_truth"

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)

    meta = {
        "input_rows": len(traj),
        "input_cols": len(traj.columns),
        "output_rows": len(out),
        "output_cols": len(out.columns),
        "ref_join_matched": ref_matched_count,
        "ref_join_unmatched": len(traj) - ref_matched_count,
        "prec_join_matched": prec_matched_count,
        "prec_join_unmatched": len(traj) - prec_matched_count,
        "ref_hwy_consistent": ref_hwy_consistent,
        "prec_hwy_consistent": prec_hwy_consistent,
        "v2_road_count": len(v2),
    }
    return out, meta


def generate_report(
    out: pd.DataFrame,
    meta: dict,
    traj_path: Path,
    v2_path: Path,
    out_csv: Path,
    report_path: Path,
) -> str:
    """Create companion verification and summary report."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    n = len(out)

    ref_rc = out["ref_v2_road_class"].value_counts(dropna=False).reindex(
        ["highway", "service_road", "ambiguous"], fill_value=0
    )
    prec_rc = out["prec_v2_road_class"].value_counts(dropna=False).reindex(
        ["highway", "service_road", "ambiguous"], fill_value=0
    )

    crosstab = pd.crosstab(
        out["ref_v2_road_class"],
        out["prec_v2_road_class"],
        rownames=["ref_v2_road_class"],
        colnames=["prec_v2_road_class"],
    ).reindex(
        index=["highway", "service_road", "ambiguous"],
        columns=["highway", "service_road", "ambiguous"],
        fill_value=0,
    )

    flag_cols = [
        "flag_ref_prec_class_disagreement",
        "flag_ref_snap_gt_25m",
        "flag_prec_snap_gt_25m",
        "flag_ref_conf_lt_0_5",
        "flag_prec_conf_lt_0_5",
        "flag_ref_ambig_lt_2m",
        "flag_prec_ambig_lt_2m",
        "flag_ref_motorway_link",
        "flag_prec_motorway_link",
    ]

    lines = [
        "# Amazon GNSS Trajectory-Label Reference Table Report (v2 Priors)",
        "",
        f"**Generated:** {now_utc}  ",
        f"**Trajectory Input (Unmodified):** `{traj_path.as_posix()}` (`{meta['input_rows']:,}` rows × `{meta['input_cols']}` cols)  ",
        f"**Road Label Input (Unmodified):** `{v2_path.as_posix()}` (`{meta['v2_road_count']:,}` features)  ",
        f"**Output Reference Table:** `{out_csv.as_posix()}` (`{meta['output_rows']:,}` rows × `{meta['output_cols']}` cols)  ",
        "",
        "> **Important Methodological Notice:** All joined `ref_v2_road_class` and `prec_v2_road_class` values are **OSM-derived road-category priors** propagated via HMM map matching, **NOT** verified trajectory ground truth. All `306,214` rows (including `ambiguous` and low-quality matches) are retained without silent filtering.",
        "",
        "---",
        "",
        "## 1. Row Count & Join Coverage Verification",
        "",
        "| Verification Check | Reference (`ref_matched_osm_id`) | Precision (`prec_matched_osm_id`) |",
        "|---|---:|---:|",
        f"| **Input / Output Row Count Match** | `{meta['input_rows']:,}` / `{meta['output_rows']:,}` | `{meta['input_rows']:,}` / `{meta['output_rows']:,}` |",
        f"| **Matched to `seattle_roads_labeled_v2.geojson`** | **{meta['ref_join_matched']:,} ({meta['ref_join_matched']/n*100:.4f}%)** | **{meta['prec_join_matched']:,} ({meta['prec_join_matched']/n*100:.4f}%)** |",
        f"| **Unmatched Rows** | `{meta['ref_join_unmatched']:,}` | `{meta['prec_join_unmatched']:,}` |",
        f"| **`matched_highway == v2.highway` (100% check)** | `{meta['ref_hwy_consistent']}` | `{meta['prec_hwy_consistent']}` |",
        f"| **Nulls in Joined `v2_road_class`** | `{int(out['ref_v2_road_class'].isna().sum()):,}` | `{int(out['prec_v2_road_class'].isna().sum()):,}` |",
        "",
        "---",
        "",
        "## 2. Joined v2 OSM-Derived Prior Class Counts",
        "",
        "| `road_class` Prior | Reference Epochs (%) | Precision Epochs (%) |",
        "|---|---:|---:|",
    ]
    for rc in ["highway", "service_road", "ambiguous"]:
        rc_ref = int(ref_rc[rc])
        rc_prec = int(prec_rc[rc])
        lines.append(
            f"| **{rc}** | {rc_ref:,} ({rc_ref/n*100:.2f}%) | {rc_prec:,} ({rc_prec/n*100:.2f}%) |"
        )
    lines.append(f"| **Total** | **{n:,} (100.00%)** | **{n:,} (100.00%)** |")

    lines.extend([
        "",
        "### Reference vs. Precision v2 Prior Cross-Tabulation",
        "",
        "```",
        crosstab.to_string(),
        "```",
        "",
        "---",
        "",
        "## 3. Quality, Disagreement & Context Flag Counts",
        "",
        "| Flag Column | True Count | Share (%) | Meaning |",
        "|---|---:|---:|---|",
    ])

    meanings = {
        "flag_ref_prec_class_disagreement": "`ref_v2_road_class != prec_v2_road_class`",
        "flag_ref_snap_gt_25m": "`ref_snap_dist_m > 25.0 m`",
        "flag_prec_snap_gt_25m": "`prec_snap_dist_m > 25.0 m`",
        "flag_ref_conf_lt_0_5": "`ref_conf_score < 0.5`",
        "flag_prec_conf_lt_0_5": "`prec_conf_score < 0.5`",
        "flag_ref_ambig_lt_2m": "`ref_ambiguity_m < 2.0 m`",
        "flag_prec_ambig_lt_2m": "`prec_ambiguity_m < 2.0 m`",
        "flag_ref_motorway_link": "`ref_matched_highway == 'motorway_link'`",
        "flag_prec_motorway_link": "`prec_matched_highway == 'motorway_link'`",
    }
    for fc in flag_cols:
        cnt = int(out[fc].sum())
        lines.append(f"| `{fc}` | {cnt:,} | {cnt/n*100:.2f}% | {meanings[fc]} |")

    lines.extend([
        "",
        "### Per-Trajectory Breakdown (Reference & Precision v2 Priors)",
        "",
        "| `trajectory_id` | Epochs | Ref `highway` | Ref `service_road` | Ref `ambiguous` | Prec `highway` | Prec `service_road` | Prec `ambiguous` | Class Disagreements |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for tid, grp in out.groupby("trajectory_id", sort=False):
        r_vc = grp["ref_v2_road_class"].value_counts()
        p_vc = grp["prec_v2_road_class"].value_counts()
        dis = int(grp["flag_ref_prec_class_disagreement"].sum())
        lines.append(
            f"| **{tid}** | {len(grp):,} | {int(r_vc.get('highway', 0)):,} | {int(r_vc.get('service_road', 0)):,} | {int(r_vc.get('ambiguous', 0)):,} | "
            f"{int(p_vc.get('highway', 0)):,} | {int(p_vc.get('service_road', 0)):,} | {int(p_vc.get('ambiguous', 0)):,} | {dis:,} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Added Columns & Leakage Caution",
        "",
        "- **Preserved Original Columns:** All `43` columns from `amazon_gnss_map_matched.csv` retained unchanged.",
        "- **Added Prior Fields (6):** `ref_v2_road_class`, `ref_v2_label_rule`, `ref_v2_label_reason`, `prec_v2_road_class`, `prec_v2_label_rule`, `prec_v2_label_reason`",
        "- **Added Flag & Provenance Fields (10):** `flag_ref_prec_class_disagreement`, `flag_ref_snap_gt_25m`, `flag_prec_snap_gt_25m`, `flag_ref_conf_lt_0_5`, `flag_prec_conf_lt_0_5`, `flag_ref_ambig_lt_2m`, `flag_prec_ambig_lt_2m`, `flag_ref_motorway_link`, `flag_prec_motorway_link`, `prior_provenance`",
        "- **Downstream ML Caution:** When constructing supervised feature matrices `X`, exclude `*_matched_*`, `*_v2_*`, agreement flags, and `ref_*` columns (when evaluating `prec_*`) to avoid label leakage.",
    ])

    report_text = "\n".join(lines) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    return report_text


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Join Seattle trajectory matches to v2 road priors.")
    parser.add_argument("--traj", type=Path, default=DEFAULT_TRAJ_CSV)
    parser.add_argument("--v2-roads", type=Path, default=DEFAULT_V2_GEOJSON)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    print("Building Seattle trajectory-label reference table (v2 priors)...", flush=True)
    out, meta = build_trajectory_labels(args.traj, args.v2_roads, args.output)
    print(f"Saved CSV ({meta['output_rows']:,} rows x {meta['output_cols']} cols) -> {args.output}", flush=True)

    report = generate_report(out, meta, args.traj, args.v2_roads, args.output, args.report)
    print(f"Saved report -> {args.report}\n", flush=True)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
