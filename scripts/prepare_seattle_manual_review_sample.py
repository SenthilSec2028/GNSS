"""
Prepare a Stratified, Geographically Varied Manual-Review Sample (v2 Priors).

Reads (strictly read-only):
  - data/labels/seattle/amazon_gnss_trajectory_labels_v2.csv (306,214 rows)
  - data/labels/seattle/seattle_roads_labeled_v2.geojson (for osm_service_subtype & name)

Writes:
  - data/labels/seattle/amazon_gnss_manual_review_sample_v2.csv
  - reports/amazon_gnss_manual_review_sample_v2_report.md

Sampling Design:
  - Selects ~240 review rows across 5 strata:
      1. highway_nominal (48 rows: 24 ref, 24 prec; motorway & motorway_link)
      2. service_road_nominal (48 rows: 24 ref, 24 prec; unspecified & alley)
      3. ambiguous_surface_and_offstreet (48 rows: 24 ref, 24 prec; primary/secondary/tertiary/residential/driveway/parking_aisle)
      4. low_conf_or_high_snap (48 rows: 24 ref, 24 prec; snap_dist_m > 25m or conf_score < 0.5)
      5. ref_prec_disagreement (48 rows: 24 distinct disagreement epochs x both ref & prec views)
  - Anti-clustering rules:
      * Minimum temporal separation >= 10.0 seconds between sampled epochs within the same trajectory (except paired ref/prec views of the same disagreement epoch).
      * Maximizes distinct matched OSM road IDs, trajectory coverage, and spatial grid cell diversity.
  - Leaves `human_review_label` and `reviewer_notes` strictly blank.
  - Labels remain explicitly marked as OSM-derived priors, NOT verified ground truth.

Usage:
    uv run python scripts/prepare_seattle_manual_review_sample.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

DEFAULT_LABELS_CSV = Path("data/labels/seattle/amazon_gnss_trajectory_labels_v2.csv")
DEFAULT_V2_GEOJSON = Path("data/labels/seattle/seattle_roads_labeled_v2.geojson")
DEFAULT_OUT_CSV = Path("data/labels/seattle/amazon_gnss_manual_review_sample_v2.csv")
DEFAULT_REPORT_PATH = Path("reports/amazon_gnss_manual_review_sample_v2_report.md")

MIN_TIME_GAP_S = 10.0  # Minimum 10 seconds (100 rows at 10 Hz) between epochs in a trajectory


def make_spatial_cell(lat: float, lon: float, step_deg: float = 0.005) -> tuple[int, int]:
    """Bin lat/lon into ~500m spatial grid cells to promote geographic spread."""
    return (int(np.floor(lat / step_deg)), int(np.floor(lon / step_deg)))


def pick_diverse_indices(
    candidates: pd.DataFrame,
    target_n: int,
    stream: str,
    used_times: dict[str, list[float]],
    used_osm_ids: set[str],
    used_cells: set[tuple[int, int]],
    min_gap_s: float = MIN_TIME_GAP_S,
    subgroup_col: str | None = None,
) -> list[int]:
    """
    Greedily select up to target_n row indices prioritizing:
      1. Balanced subgroup representation (if subgroup_col is given)
      2. Unseen spatial grid cells (~500m)
      3. Unseen matched OSM road IDs
      4. Spread across all 4 trajectories
    Enforces >= min_gap_s separation from already selected epochs in the same trajectory.
    """
    if candidates.empty or target_n <= 0:
        return []

    lat_col = f"{stream}_lat_deg"
    lon_col = f"{stream}_lon_deg"
    osm_col = f"{stream}_matched_osm_id"

    selected: list[int] = []

    def is_time_ok(tid: str, tow: float) -> bool:
        return all(abs(tow - t0) >= min_gap_s for t0 in used_times.get(tid, []))

    def register(idx: int, row: pd.Series) -> None:
        tid = str(row["trajectory_id"])
        tow = float(row["gps_tow_sec"])
        used_times.setdefault(tid, []).append(tow)
        used_osm_ids.add(str(row[osm_col]))
        used_cells.add(make_spatial_cell(float(row[lat_col]), float(row[lon_col])))
        selected.append(idx)

    # Pre-downsample candidates to at most 1 row per 1 Hz block (step=10) for fast selection
    pool = candidates.iloc[::10].copy() if len(candidates) > 500 else candidates.copy()
    pool = pool.sample(frac=1.0, random_state=42)  # deterministic shuffle before scoring

    subgroups = list(pool[subgroup_col].dropna().unique()) if subgroup_col else [None]
    traj_order = ["trajectory_01", "trajectory_02", "trajectory_03", "trajectory_04"]

    # Round-robin across subgroups and trajectories, preferring unseen cells and unseen osm_ids
    sg_idx = 0
    tr_idx = 0
    stalled_rounds = 0
    max_stalled = len(subgroups) * len(traj_order) * 2

    while len(selected) < target_n and stalled_rounds < max_stalled:
        sg = subgroups[sg_idx % len(subgroups)]
        tid = traj_order[tr_idx % len(traj_order)]
        sg_idx += 1
        if sg_idx % len(subgroups) == 0:
            tr_idx += 1

        sub = pool[pool["trajectory_id"] == tid]
        if sg is not None and subgroup_col is not None:
            sub = sub[sub[subgroup_col] == sg]

        picked = False
        # Pass 1: unseen cell AND unseen osm_id
        # Pass 2: unseen osm_id
        # Pass 3: any time-valid candidate
        for pass_level in (1, 2, 3):
            for idx, row in sub.iterrows():
                if idx in selected:
                    continue
                if not is_time_ok(tid, float(row["gps_tow_sec"])):
                    continue
                oid = str(row[osm_col])
                cell = make_spatial_cell(float(row[lat_col]), float(row[lon_col]))
                if pass_level == 1 and (cell in used_cells or oid in used_osm_ids):
                    continue
                if pass_level == 2 and oid in used_osm_ids:
                    continue
                register(idx, row)
                picked = True
                break
            if picked:
                break

        if picked:
            stalled_rounds = 0
        else:
            stalled_rounds += 1

    return selected


def format_review_rows(
    df: pd.DataFrame,
    indices: list[int],
    stream: str,
    stratum: str,
    subtype_map: dict[str, str | None],
) -> list[dict]:
    """Extract standardized review columns for a list of selected row indices."""
    other_stream = "prec" if stream == "ref" else "ref"
    stream_label = "reference" if stream == "ref" else "precision"

    rows: list[dict] = []
    for idx in indices:
        r = df.loc[idx]
        osm_id = str(r[f"{stream}_matched_osm_id"])
        counterpart_osm_id = str(r[f"{other_stream}_matched_osm_id"])
        rows.append(
            {
                "sample_stratum": stratum,
                "stream": stream_label,
                "trajectory_id": r["trajectory_id"],
                "gps_week": int(r["gps_week"]),
                "gps_tow_sec": float(r["gps_tow_sec"]),
                "lat_deg": float(r[f"{stream}_lat_deg"]),
                "lon_deg": float(r[f"{stream}_lon_deg"]),
                "sog_mps": float(r[f"{stream}_sog_mps"]),
                "cog_deg": float(r[f"{stream}_cog_deg"]),
                "matched_osm_id": osm_id,
                "matched_highway": r[f"{stream}_matched_highway"],
                "matched_name": r[f"{stream}_matched_name"] if pd.notna(r[f"{stream}_matched_name"]) else "",
                "osm_service_subtype": subtype_map.get(osm_id) or "",
                "prior_road_class": r[f"{stream}_v2_road_class"],
                "prior_label_rule": r[f"{stream}_v2_label_rule"],
                "snap_distance_m": float(r[f"{stream}_snap_dist_m"]),
                "confidence_score": float(r[f"{stream}_conf_score"]),
                "ambiguity_margin_m": float(r[f"{stream}_ambiguity_m"]),
                "cand_count": int(r[f"{stream}_cand_count"]),
                "counterpart_matched_osm_id": counterpart_osm_id,
                "counterpart_prior_class": r[f"{other_stream}_v2_road_class"],
                "flag_ref_prec_class_disagreement": bool(r["flag_ref_prec_class_disagreement"]),
                "flag_snap_gt_25m": bool(r[f"flag_{stream}_snap_gt_25m"]),
                "flag_conf_lt_0_5": bool(r[f"flag_{stream}_conf_lt_0_5"]),
                "flag_ambig_lt_2m": bool(r[f"flag_{stream}_ambig_lt_2m"]),
                "flag_motorway_link": bool(r[f"flag_{stream}_motorway_link"]),
                "prior_provenance": r["prior_provenance"],
                "human_review_label": "",
                "reviewer_notes": "",
            }
        )
    return rows


def build_manual_review_sample(
    labels_csv: Path,
    v2_geojson: Path,
    out_csv: Path,
    report_path: Path,
) -> None:
    """Build stratified manual-review CSV and companion report."""
    if not labels_csv.is_file():
        raise FileNotFoundError(f"Trajectory labels CSV not found: {labels_csv}")
    if not v2_geojson.is_file():
        raise FileNotFoundError(f"v2 GeoJSON not found: {v2_geojson}")

    if out_csv.resolve() == labels_csv.resolve():
        raise ValueError("Refusing to overwrite source trajectory labels CSV.")

    print(f"Loading {labels_csv}...", flush=True)
    df = pd.read_csv(labels_csv, low_memory=False)

    print(f"Loading subtype lookup from {v2_geojson}...", flush=True)
    v2 = gpd.read_file(v2_geojson)[["osm_id", "osm_service_subtype"]]
    subtype_map: dict[str, str | None] = dict(
        zip(
            v2["osm_id"].astype(str),
            v2["osm_service_subtype"].where(v2["osm_service_subtype"].notna(), None),
        )
    )

    used_times: dict[str, list[float]] = {}
    used_osm_ref: set[str] = set()
    used_osm_prec: set[str] = set()
    used_cells: set[tuple[int, int]] = set()

    review_records: list[dict] = []

    # Stratum 1: highway nominal (24 ref, 24 prec; balanced motorway & motorway_link)
    for stream, osm_set in [("ref", used_osm_ref), ("prec", used_osm_prec)]:
        cands = df[
            (df[f"{stream}_v2_road_class"] == "highway")
            & (~df[f"flag_{stream}_snap_gt_25m"])
            & (~df[f"flag_{stream}_conf_lt_0_5"])
        ]
        idxs = pick_diverse_indices(
            cands, 24, stream, used_times, osm_set, used_cells,
            subgroup_col=f"{stream}_matched_highway",
        )
        review_records.extend(format_review_rows(df, idxs, stream, "highway_nominal", subtype_map))

    # Stratum 2: service_road nominal (24 ref, 24 prec; balanced unspecified & alley)
    for stream, osm_set in [("ref", used_osm_ref), ("prec", used_osm_prec)]:
        cands = df[
            (df[f"{stream}_v2_road_class"] == "service_road")
            & (~df[f"flag_{stream}_snap_gt_25m"])
            & (~df[f"flag_{stream}_conf_lt_0_5"])
        ]
        idxs = pick_diverse_indices(
            cands, 24, stream, used_times, osm_set, used_cells,
            subgroup_col=f"{stream}_v2_label_rule",
        )
        review_records.extend(format_review_rows(df, idxs, stream, "service_road_nominal", subtype_map))

    # Stratum 3: ambiguous surface & off-street (24 ref, 24 prec; balanced across rules)
    for stream, osm_set in [("ref", used_osm_ref), ("prec", used_osm_prec)]:
        cands = df[
            (df[f"{stream}_v2_road_class"] == "ambiguous")
            & (~df[f"flag_{stream}_snap_gt_25m"])
            & (~df[f"flag_{stream}_conf_lt_0_5"])
        ]
        idxs = pick_diverse_indices(
            cands, 24, stream, used_times, osm_set, used_cells,
            subgroup_col=f"{stream}_v2_label_rule",
        )
        review_records.extend(format_review_rows(df, idxs, stream, "ambiguous_nominal", subtype_map))

    # Stratum 4: low-confidence or high-snap-distance cases (24 ref, 24 prec)
    for stream, osm_set in [("ref", used_osm_ref), ("prec", used_osm_prec)]:
        cands = df[
            df[f"flag_{stream}_snap_gt_25m"] | df[f"flag_{stream}_conf_lt_0_5"]
        ]
        idxs = pick_diverse_indices(
            cands, 24, stream, used_times, osm_set, used_cells,
            subgroup_col=f"{stream}_v2_road_class",
        )
        review_records.extend(format_review_rows(df, idxs, stream, "low_conf_or_high_snap", subtype_map))

    # Stratum 5: reference/precision disagreements (24 distinct epochs, both ref & prec rows -> 48 rows)
    disagree_cands = df[df["flag_ref_prec_class_disagreement"]].copy()
    disagree_cands["disagree_pair"] = (
        disagree_cands["ref_v2_road_class"].astype(str)
        + "->"
        + disagree_cands["prec_v2_road_class"].astype(str)
    )
    dis_idxs = pick_diverse_indices(
        disagree_cands, 24, "prec", used_times, used_osm_prec, used_cells,
        subgroup_col="disagree_pair",
    )
    for idx in dis_idxs:
        review_records.extend(format_review_rows(df, [idx], "ref", "ref_prec_disagreement", subtype_map))
        review_records.extend(format_review_rows(df, [idx], "prec", "ref_prec_disagreement", subtype_map))

    review_df = pd.DataFrame(review_records)
    review_df.insert(0, "review_id", [f"REV_{i:04d}" for i in range(1, len(review_df) + 1)])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    review_df.to_csv(out_csv, index=False)

    # Verify human review columns are strictly blank
    assert (review_df["human_review_label"] == "").all()
    assert (review_df["reviewer_notes"] == "").all()

    report_text = format_report(review_df, labels_csv, out_csv)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")

    print(f"Saved manual review sample ({len(review_df)} rows) -> {out_csv}", flush=True)
    print(f"Saved companion report -> {report_path}\n", flush=True)
    print(report_text)


def format_report(review_df: pd.DataFrame, labels_csv: Path, out_csv: Path) -> str:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    n = len(review_df)

    # Check minimum temporal separation per (trajectory, stream)
    min_gaps: list[float] = []
    for (_, _), grp in review_df.groupby(["trajectory_id", "stream"]):
        tows = np.sort(grp["gps_tow_sec"].values)
        if len(tows) > 1:
            min_gaps.append(float(np.diff(tows).min()))
    global_min_gap = min(min_gaps) if min_gaps else 0.0

    stratum_vc = review_df["sample_stratum"].value_counts()
    stream_vc = review_df["stream"].value_counts()
    class_vc = review_df["prior_road_class"].value_counts()
    traj_vc = review_df["trajectory_id"].value_counts().sort_index()
    rule_vc = review_df["prior_label_rule"].value_counts()

    lines = [
        "# Seattle GNSS Manual-Review Sample Report (v2 Priors)",
        "",
        f"**Generated:** {now_utc}  ",
        f"**Source Table (Unmodified):** `{labels_csv.as_posix()}` (`306,214` epochs)  ",
        f"**Output Review CSV:** `{out_csv.as_posix()}` (`{n}` review rows)  ",
        "",
        "> **Important Notice:** All `prior_road_class` and `prior_label_rule` values in this sample are **OSM-derived map-matched priors**, **NOT** verified ground-truth labels. Both `human_review_label` and `reviewer_notes` are intentionally left **100% blank** for independent human verification.",
        "",
        "---",
        "",
        "## 1. Sampling Method & Anti-Clustering Guarantees",
        "",
        "1. **Stratified Coverage (`5` strata):** Balances nominal `highway`, nominal `service_road`, nominal `ambiguous`, low-confidence/large-snap cases (`conf_score < 0.5` or `snap_distance_m > 25 m`), and `reference`/`precision` class disagreements.",
        f"2. **Temporal De-duplication:** Enforced a minimum `{MIN_TIME_GAP_S:.1f} s` (`>= 100` rows at 10 Hz) gap between distinct sampled epochs within each trajectory (measured minimum gap within any `(trajectory_id, stream)`: **`{global_min_gap:.1f} s`**).",
        "3. **Spatial & OSM Road Diversity:** Prioritized unseen `~500 m` spatial grid cells and unseen `matched_osm_id`s in round-robin across all 4 trajectories and sub-categories.",
        f"4. **Distinct Geographic & Road Spread:** Covers **`{review_df['matched_osm_id'].nunique()}`** distinct matched OSM road IDs across **`{len(review_df[['lat_deg', 'lon_deg']].apply(lambda r: (round(r['lat_deg'], 3), round(r['lon_deg'], 3)), axis=1).drop_duplicates())}`** distinct ~100 m coordinate neighborhoods.",
        "",
        "---",
        "",
        "## 2. Sample Composition Counts",
        "",
        "### By Sampling Stratum",
        "",
        "| `sample_stratum` | Rows | Share (%) |",
        "|---|---:|---:|",
    ]
    for k, v in stratum_vc.items():
        lines.append(f"| `{k}` | {int(v)} | {v/n*100:.1f}% |")

    lines.extend([
        "",
        "### By GNSS Stream & Trajectory",
        "",
        "| Dimension | Category | Rows |",
        "|---|---|---:|",
    ])
    for k, v in stream_vc.items():
        lines.append(f"| `stream` | `{k}` | {int(v)} |")
    for k, v in traj_vc.items():
        lines.append(f"| `trajectory_id` | `{k}` | {int(v)} |")

    lines.extend([
        "",
        "### By v2 OSM-Derived Prior Class (`prior_road_class`) & Rule",
        "",
        "| `prior_road_class` | Rows |",
        "|---|---:|",
    ])
    for k, v in class_vc.items():
        lines.append(f"| **{k}** | {int(v)} |")

    lines.extend([
        "",
        "| `prior_label_rule` | Rows |",
        "|---|---:|",
    ])
    for k, v in rule_vc.items():
        lines.append(f"| `{k}` | {int(v)} |")

    lines.extend([
        "",
        "### Quality & Edge-Case Flag Coverage in Sample",
        "",
        f"- `flag_ref_prec_class_disagreement == True`: **{int(review_df['flag_ref_prec_class_disagreement'].sum())}** rows",
        f"- `flag_snap_gt_25m == True`: **{int(review_df['flag_snap_gt_25m'].sum())}** rows",
        f"- `flag_conf_lt_0_5 == True`: **{int(review_df['flag_conf_lt_0_5'].sum())}** rows",
        f"- `flag_ambig_lt_2m == True`: **{int(review_df['flag_ambig_lt_2m'].sum())}** rows",
        f"- `flag_motorway_link == True`: **{int(review_df['flag_motorway_link'].sum())}** rows",
        f"- Blank `human_review_label` rows: **{int((review_df['human_review_label'] == '').sum())} / {n}**",
        f"- Blank `reviewer_notes` rows: **{int((review_df['reviewer_notes'] == '').sum())} / {n}**",
    ])

    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create stratified manual-review sample CSV.")
    parser.add_argument("--labels-csv", type=Path, default=DEFAULT_LABELS_CSV)
    parser.add_argument("--v2-geojson", type=Path, default=DEFAULT_V2_GEOJSON)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    build_manual_review_sample(args.labels_csv, args.v2_geojson, args.output, args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
