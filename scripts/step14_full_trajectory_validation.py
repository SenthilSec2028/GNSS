"""
Step 14 — Full-Trajectory Validation & Classification Audit.

Official Project Title:
    DEVELOPING MAP-MATCHING: AI-ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD

Runs the exact Step 13 `IntegratedGNSSPipeline` and all three frozen Step 12 model
bundles (Set A baseline, Set F primary, Set G secondary) across ALL 306,214 10 Hz
epochs of the four complete Amazon Precision GNSS Seattle trajectories.

Strictly read-only with respect to:
  - All frozen Step 12 model bundles & manifest
  - All original GNSS datasets & feature tables
  - All human-verified labels & prior reports
  - Existing Step 13 runtime DB (`data/runtime/gnss_app_local.db`)

Writes ONLY new Step 14 artifacts:
  - data/runtime/step14_full_validation.db
  - reports/step14_model_comparison.csv
  - reports/step14_trajectory_summary.csv
  - reports/step14_classification_distribution.csv
  - reports/step14_map_matching_evaluation.csv
  - reports/step14_audit_metrics.json          (exact machine-readable audit summary)
  - reports/visualizations/step14_classification_distribution.png
  - reports/visualizations/step14_model_comparison.png
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (str(BACKEND_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.core.storage import AppRepository  # noqa: E402
from app.services.pipeline_service import IntegratedGNSSPipeline  # noqa: E402
from build_seattle_gnss_features_v2 import FEATURE_COLUMNS  # noqa: E402

SAMPLE_CSV = PROJECT_ROOT / "data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv"
FEATURES_V2_CSV = PROJECT_ROOT / "data/processed/amazon_gnss/amazon_gnss_features_v2.csv"
VAL_DB_PATH = PROJECT_ROOT / "data/runtime/step14_full_validation.db"
REPORTS_DIR = PROJECT_ROOT / "reports"
VIZ_DIR = REPORTS_DIR / "visualizations"

RAW_COLS_KEEP = [
    "trajectory_id",
    "gps_week",
    "gps_tow_sec",
    "prec_lat_deg",
    "prec_lon_deg",
    "prec_alt_m",
    "prec_sog_mps",
    "prec_cog_deg",
    "prec_vert_vel_mps",
    "prec_ehpe_m",
    "prec_evpe_m",
    "prec_pos_mode",
]
MODEL_TIERS = ("baseline", "primary", "secondary")
TIER_SHORT = {"baseline": "Set A (GNSS-Only)", "primary": "Set F (Tag-Free Multi)", "secondary": "Set G (OSM-Assisted)"}
CLASSES = ("HIGHWAY", "SERVICE_ROAD", "URBAN_ARTERIAL_OR_COLLECTOR", "UNCERTAIN")

PROTECTED_FILES = [
    "data/labels/seattle/seattle_human_review_decisions_v1.csv",
    "data/processed/amazon_gnss/human_verified_ml_features.csv",
    "data/processed/amazon_gnss/amazon_gnss_features_v2.csv",
    "data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv",
    "data/labels/seattle/seattle_roads_labeled_v2.geojson",
    "data/labels/seattle/seattle_advanced_predictions_v1.csv",
    "ml/models/seattle_exploratory_logreg_v1.joblib",
    "ml/models/seattle_exploratory_rf_v1.joblib",
    "ml/models/seattle_final_gnss_only_set_a_v1.joblib",
    "ml/models/seattle_final_tag_free_multi_set_f_v1.joblib",
    "ml/models/seattle_final_osm_assisted_set_g_v1.joblib",
    "ml/models/seattle_final_models_manifest_v1.json",
    "reports/step11_independent_validation_report.md",
]
STEP13_DB_PATH = PROJECT_ROOT / "data/runtime/gnss_app_local.db"


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_rss_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) on Windows via psapi.GetProcessMemoryInfo."""
    try:
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        proc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024 * 1024), 2), round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return -1.0, -1.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def highway_category(hw: str) -> str:
    h = str(hw or "").strip().lower()
    if h in {"motorway", "motorway_link"}:
        return "motorway_family"
    if h in {"trunk", "trunk_link"}:
        return "trunk_family"
    if h in {"primary", "primary_link"}:
        return "primary_family"
    if h in {"secondary", "secondary_link"}:
        return "secondary_family"
    if h in {"tertiary", "tertiary_link"}:
        return "tertiary_family"
    if h == "service":
        return "service"
    if h == "residential":
        return "residential"
    return "other_local"


def count_switches(seq: list[str]) -> int:
    return sum(1 for a, b in zip(seq[:-1], seq[1:]) if a != b) if len(seq) >= 2 else 0


def haversine_m(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371000.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def parse_abstention_bucket(reason: str, predicted_class: str) -> str:
    if predicted_class != "UNCERTAIN":
        return "classified"
    s = str(reason or "")
    if s.startswith("insufficient_valid_features"):
        return "insufficient_valid_features"
    if s.startswith("abstain("):
        return "ensemble_gate_or_disagreement"
    return "other_uncertain"


def compute_transition_audit(
    pts_df: pd.DataFrame,
    pipe: IntegratedGNSSPipeline,
) -> dict[str, Any]:
    """Audit nearest-road vs HMM switching, snap distances, confidence, and implausible transitions."""
    near_ids = pts_df["nearest_osm_id"].astype(str).tolist()
    hmm_ids = pts_df["matched_osm_id"].astype(str).tolist()
    near_cats = [highway_category(h) for h in pts_df["nearest_highway"]]
    hmm_cats = [highway_category(h) for h in pts_df["matched_highway"]]
    near_hws = pts_df["nearest_highway"].astype(str).tolist()
    hmm_hws = pts_df["matched_highway"].astype(str).tolist()

    n_anc = len(pts_df)
    n_trans = max(0, n_anc - 1)
    sw_near = count_switches(near_ids)
    sw_hmm = count_switches(hmm_ids)
    cat_sw_near = count_switches(near_cats)
    cat_sw_hmm = count_switches(hmm_cats)

    near_snaps = pts_df["nearest_snap_dist_m"].to_numpy(dtype=np.float64)
    hmm_snaps = pts_df["snap_distance_m"].to_numpy(dtype=np.float64)
    hmm_conf = pts_df["hmm_confidence"].to_numpy(dtype=np.float64)
    hmm_ambig = pts_df["ambiguity_margin_m"].to_numpy(dtype=np.float64)

    # Check consecutive GNSS anchor speeds and geometric road-way jumps
    dt_anc = np.diff(pts_df["gps_tow_sec"].to_numpy(dtype=np.float64))
    step_d = haversine_m(
        pts_df["lat_deg"].to_numpy(dtype=np.float64)[:-1],
        pts_df["lon_deg"].to_numpy(dtype=np.float64)[:-1],
        pts_df["lat_deg"].to_numpy(dtype=np.float64)[1:],
        pts_df["lon_deg"].to_numpy(dtype=np.float64)[1:],
    )
    implied_mps = np.where(dt_anc > 0, step_d / dt_anc, np.nan)
    speed_spikes_gt_50 = int((implied_mps > 50.0).sum())

    # Check non-adjacent road transitions (neither same way nor touching in 1m UTM endpoint graph)
    # and direct motorway <-> residential/service transitions (no ramp/arterial in between)
    non_adj_near = 0
    non_adj_hmm = 0
    mw_local_jump_near = 0
    mw_local_jump_hmm = 0
    geom_cache: dict[str, Any] = {}

    def ways_connected(a: str, b: str) -> bool:
        if a == b:
            return True
        if a not in pipe.roads_utm_by_id.index or b not in pipe.roads_utm_by_id.index:
            return False
        if a not in geom_cache:
            ra = pipe.roads_utm_by_id.loc[a]
            geom_cache[a] = (ra.iloc[0] if isinstance(ra, pd.DataFrame) else ra).geometry
        if b not in geom_cache:
            rb = pipe.roads_utm_by_id.loc[b]
            geom_cache[b] = (rb.iloc[0] if isinstance(rb, pd.DataFrame) else rb).geometry
        return float(geom_cache[a].distance(geom_cache[b])) <= 5.0

    local_direct = {"residential", "service"}
    for i in range(n_trans):
        if near_ids[i] != near_ids[i + 1]:
            if not ways_connected(near_ids[i], near_ids[i + 1]):
                non_adj_near += 1
            if (near_hws[i] == "motorway" and near_hws[i + 1] in local_direct) or (
                near_hws[i + 1] == "motorway" and near_hws[i] in local_direct
            ):
                mw_local_jump_near += 1
        if hmm_ids[i] != hmm_ids[i + 1]:
            if not ways_connected(hmm_ids[i], hmm_ids[i + 1]):
                non_adj_hmm += 1
            if (hmm_hws[i] == "motorway" and hmm_hws[i + 1] in local_direct) or (
                hmm_hws[i + 1] == "motorway" and hmm_hws[i] in local_direct
            ):
                mw_local_jump_hmm += 1

    return {
        "n_anchors": n_anc,
        "n_transitions": n_trans,
        "unique_nearest_roads": len(set(near_ids)),
        "unique_hmm_roads": len(set(hmm_ids)),
        "nearest_hmm_override_count": int(sum(1 for a, b in zip(near_ids, hmm_ids) if a != b)),
        "nearest_hmm_override_pct": round(100.0 * sum(1 for a, b in zip(near_ids, hmm_ids) if a != b) / max(n_anc, 1), 3),
        "road_switches_nearest": sw_near,
        "road_switches_hmm": sw_hmm,
        "road_switch_rate_nearest_per_100": round(100.0 * sw_near / max(n_trans, 1), 3),
        "road_switch_rate_hmm_per_100": round(100.0 * sw_hmm / max(n_trans, 1), 3),
        "road_switch_reduction_pct": round(100.0 * (sw_near - sw_hmm) / sw_near, 2) if sw_near > 0 else 0.0,
        "cat_switches_nearest": cat_sw_near,
        "cat_switches_hmm": cat_sw_hmm,
        "cat_switch_rate_nearest_per_100": round(100.0 * cat_sw_near / max(n_trans, 1), 3),
        "cat_switch_rate_hmm_per_100": round(100.0 * cat_sw_hmm / max(n_trans, 1), 3),
        "cat_switch_reduction_pct": round(100.0 * (cat_sw_near - cat_sw_hmm) / cat_sw_near, 2) if cat_sw_near > 0 else 0.0,
        "nearest_snap_mean_m": round(float(np.mean(near_snaps)), 3),
        "nearest_snap_median_m": round(float(np.median(near_snaps)), 3),
        "nearest_snap_p95_m": round(float(np.percentile(near_snaps, 95)), 3),
        "nearest_snap_max_m": round(float(np.max(near_snaps)), 3),
        "hmm_snap_mean_m": round(float(np.mean(hmm_snaps)), 3),
        "hmm_snap_median_m": round(float(np.median(hmm_snaps)), 3),
        "hmm_snap_p95_m": round(float(np.percentile(hmm_snaps, 95)), 3),
        "hmm_snap_max_m": round(float(np.max(hmm_snaps)), 3),
        "hmm_conf_mean": round(float(np.mean(hmm_conf)), 4),
        "hmm_conf_median": round(float(np.median(hmm_conf)), 4),
        "hmm_conf_p10": round(float(np.percentile(hmm_conf, 10)), 4),
        "hmm_conf_lt_0_5_count": int((hmm_conf < 0.5).sum()),
        "hmm_ambig_mean_m": round(float(np.mean(hmm_ambig)), 3),
        "hmm_ambig_lt_3m_count": int((hmm_ambig < 3.0).sum()),
        "non_adjacent_switches_nearest": non_adj_near,
        "non_adjacent_switches_hmm": non_adj_hmm,
        "direct_mw_local_jumps_nearest": mw_local_jump_near,
        "direct_mw_local_jumps_hmm": mw_local_jump_hmm,
        "implied_speed_spikes_gt_50mps": speed_spikes_gt_50,
    }


def main() -> int:
    t_all = time.perf_counter()
    tracemalloc.start()

    print("=== Step 14 Full-Trajectory Validation & Classification Audit ===", flush=True)
    pre_hashes = {rel: sha256_file(PROJECT_ROOT / rel) for rel in PROTECTED_FILES}
    step13_db_pre = sha256_file(STEP13_DB_PATH) if STEP13_DB_PATH.is_file() else None

    # Use a fresh dedicated validation DB (never duplicates/touches Step 13 runtime DB)
    if VAL_DB_PATH.exists():
        VAL_DB_PATH.unlink()
    repo = AppRepository(override_sqlite_path=VAL_DB_PATH)
    t0 = time.perf_counter()
    pipe = IntegratedGNSSPipeline()
    init_sec = round(time.perf_counter() - t0, 2)
    rss_init, peak_init = get_rss_mb()
    print(f"Pipeline ready in {init_sec}s | osm_ways={pipe.osm_road_count} | rss={rss_init} MB (peak={peak_init} MB)", flush=True)

    # Read complete standardized precision dataset strictly excluding ref_* columns
    raw_all = pd.read_csv(SAMPLE_CSV, usecols=RAW_COLS_KEEP, low_memory=False)
    total_input_rows = int(len(raw_all))
    print(f"Loaded raw precision-only dataset: {total_input_rows:,} rows x {raw_all.shape[1]} cols (ref_* excluded)", flush=True)

    # Read v2 feature reference for 100% full-dataset parity check (306,214 rows!)
    ref_v2 = pd.read_csv(
        FEATURES_V2_CSV,
        usecols=["trajectory_id", "gps_week", "gps_tow_sec"] + FEATURE_COLUMNS,
        low_memory=False,
    )
    print(f"Loaded features_v2 reference: {len(ref_v2):,} rows for full parity audit", flush=True)

    traj_ids = sorted(raw_all["trajectory_id"].astype(str).unique().tolist())
    traj_summary_rows: list[dict[str, Any]] = []
    mm_rows: list[dict[str, Any]] = []
    dist_rows: list[dict[str, Any]] = []
    all_tier_dfs: dict[str, list[pd.DataFrame]] = {t: [] for t in MODEL_TIERS}
    parity_report: dict[str, Any] = {}
    slice_diag_t1: dict[str, Any] = {}
    tier_timings: dict[str, float] = {t: 0.0 for t in MODEL_TIERS}
    mw_audit: dict[str, Any] = {}
    agreement_rows: list[dict[str, Any]] = []
    max_rss_seen = peak_init

    for tid in traj_ids:
        t_traj = time.perf_counter()
        sub_raw = raw_all[raw_all["trajectory_id"] == tid].copy().reset_index(drop=True)
        n_in = int(len(sub_raw))
        dup_in = int(sub_raw.duplicated(subset=["gps_week", "gps_tow_sec"]).sum())
        std_df, err_stats = pipe.parse_and_validate_gnss_df(sub_raw, default_traj_id=tid)
        n_valid = int(len(std_df))
        bad_dropped = n_in - n_valid

        # Full-trajectory 33-feature v2 parity check
        t_feat = time.perf_counter()
        gnss_feats = pipe._compute_gnss_features_exact(std_df)
        feat_sec = round(time.perf_counter() - t_feat, 3)
        inf_count = int(np.isinf(gnss_feats.to_numpy(dtype=np.float64)).sum())

        ref_sub = ref_v2[ref_v2["trajectory_id"] == tid].sort_values(["gps_week", "gps_tow_sec"]).reset_index(drop=True)
        max_abs_diff = 0.0
        worst_col = ""
        nan_mask_mismatches = 0
        key_match = (
            len(ref_sub) == n_valid
            and np.array_equal(std_df["gps_week"].to_numpy(), ref_sub["gps_week"].to_numpy())
            and np.allclose(std_df["gps_tow_sec"].to_numpy(), ref_sub["gps_tow_sec"].to_numpy(), atol=1e-4)
        )
        if key_match:
            for col in FEATURE_COLUMNS:
                a = gnss_feats[col].to_numpy(dtype=np.float64)
                b = ref_sub[col].to_numpy(dtype=np.float64)
                na_a, na_b = np.isnan(a), np.isnan(b)
                if not np.array_equal(na_a, na_b):
                    nan_mask_mismatches += 1
                elif (~na_a).any():
                    d = float(np.max(np.abs(a[~na_a] - b[~na_b])))
                    if d > max_abs_diff:
                        max_abs_diff = d
                        worst_col = col
        parity_report[tid] = {
            "rows_compared": n_valid,
            "key_match": bool(key_match),
            "nan_mask_mismatches": nan_mask_mismatches,
            "max_abs_diff": round(max_abs_diff, 8),
            "worst_col": worst_col,
            "infinite_feature_values": inf_count,
            "feature_extract_sec": feat_sec,
        }

        # Persist trajectory metadata in validation DB (store compact summary marker in raw_points_json to keep DB fast & tiny? No, store real bbox/error_stats + lightweight decimated raw preview so GET /api/results works cleanly!)
        decim_idx = np.arange(0, len(std_df), 10)
        if decim_idx[-1] != len(std_df) - 1:
            decim_idx = np.append(decim_idx, len(std_df) - 1)
        raw_preview = [
            {
                "trajectory_id": tid,
                "gps_week": int(std_df.at[i, "gps_week"]),
                "gps_tow_sec": float(std_df.at[i, "gps_tow_sec"]),
                "prec_lat_deg": float(std_df.at[i, "prec_lat_deg"]),
                "prec_lon_deg": float(std_df.at[i, "prec_lon_deg"]),
                "prec_ehpe_m": float(std_df.at[i, "prec_ehpe_m"]),
            }
            for i in decim_idx
        ]
        repo.upsert_trajectory(
            trajectory_id=tid,
            filename=f"amazon_gnss_all_trajectories.csv[{tid}:FULL_{n_valid}]",
            source_type="step14_full_validation",
            point_count=n_valid,
            anchor_count=len(decim_idx),
            duration_sec=err_stats["duration_sec"],
            bbox=err_stats["bbox"],
            error_stats=err_stats,
            raw_points=raw_preview,
        )

        per_tier_pts: dict[str, pd.DataFrame] = {}
        per_tier_sec: dict[str, float] = {}
        mm_metrics: dict[str, Any] = {}
        run_ids_by_tier: dict[str, str] = {}

        for tier in MODEL_TIERS:
            t_m = time.perf_counter()
            out = pipe.process_trajectory(std_df, trajectory_id=tid, model_tier=tier, stride=10)
            elapsed_m = time.perf_counter() - t_m
            per_tier_sec[tier] = round(elapsed_m, 3)
            tier_timings[tier] += elapsed_m

            run_meta = out["run_meta"]
            pts_list = out["points"]
            run_ids_by_tier[tier] = run_meta["run_id"]
            repo.save_run(run_meta, pts_list)

            pdf = pd.DataFrame(pts_list)
            pdf["abstention_bucket"] = [parse_abstention_bucket(r, c) for r, c in zip(pdf["abstention_reason"], pdf["predicted_class"])]
            pdf["model_tier"] = tier
            per_tier_pts[tier] = pdf
            all_tier_dfs[tier].append(pdf)

            if tier == "primary":
                mm_metrics = compute_transition_audit(pdf, pipe)

            # Save classification distribution rows by class
            cc = pdf["predicted_class"].value_counts().to_dict()
            for cls in CLASSES:
                cnt = int(cc.get(cls, 0))
                dist_rows.append({
                    "trajectory_id": tid,
                    "model_tier": tier,
                    "model_name": TIER_SHORT[tier],
                    "predicted_class": cls,
                    "count": cnt,
                    "pct_of_anchors": round(100.0 * cnt / len(pdf), 3),
                })

            print(
                f"  [{tid}] {tier:9s} | {len(pdf):,} anchors | {elapsed_m:5.2f}s | "
                f"HW={cc.get('HIGHWAY',0)} SR={cc.get('SERVICE_ROAD',0)} "
                f"ART={cc.get('URBAN_ARTERIAL_OR_COLLECTOR',0)} UNC={cc.get('UNCERTAIN',0)}",
                flush=True,
            )

        # Pairwise agreement across identical HMM anchors
        df_a, df_f, df_g = per_tier_pts["baseline"], per_tier_pts["primary"], per_tier_pts["secondary"]
        assert list(df_a["epoch_idx"]) == list(df_f["epoch_idx"]) == list(df_g["epoch_idx"])
        assert list(df_a["matched_osm_id"]) == list(df_f["matched_osm_id"]) == list(df_g["matched_osm_id"])
        agreement_rows.append({
            "trajectory_id": tid,
            "n_anchors": len(df_f),
            "agree_F_vs_A": int((df_f["predicted_class"] == df_a["predicted_class"]).sum()),
            "agree_F_vs_G": int((df_f["predicted_class"] == df_g["predicted_class"]).sum()),
            "agree_A_vs_G": int((df_a["predicted_class"] == df_g["predicted_class"]).sum()),
            "agree_all_3": int(((df_f["predicted_class"] == df_a["predicted_class"]) & (df_f["predicted_class"] == df_g["predicted_class"])).sum()),
        })

        # Special audit on Step 13's first-2,500-epoch slice of trajectory_01
        if tid == "trajectory_01":
            for tier, tdf in per_tier_pts.items():
                sl = tdf[tdf["epoch_idx"] <= 2500].copy()
                slice_diag_t1[tier] = {
                    "n_anchors": int(len(sl)),
                    "matched_highway_counts": sl["matched_highway"].value_counts().to_dict(),
                    "predicted_class_counts": sl["predicted_class"].value_counts().to_dict(),
                    "abstention_buckets": sl["abstention_bucket"].value_counts().to_dict(),
                    "prob_hw_stats": sl["prob_highway"].dropna().describe().round(4).to_dict() if sl["prob_highway"].notna().any() else {},
                    "sog_stats": sl["sog_mps"].describe().round(3).to_dict(),
                    "missing_feat_counts": sl["missing_feature_count"].value_counts().sort_index().to_dict(),
                }
            # Also find the VERY FIRST motorway/motorway_link anchor & first HIGHW predicted anchor in trajectory_01
            f_df = per_tier_pts["primary"]
            mw_hits = f_df[f_df["matched_highway"].isin(["motorway", "motorway_link"])]
            hw_hits = f_df[f_df["predicted_class"] == "HIGHWAY"]
            slice_diag_t1["first_motorway_epoch_in_t1"] = int(mw_hits["epoch_idx"].iloc[0]) if len(mw_hits) else None
            slice_diag_t1["first_set_f_highway_epoch_in_t1"] = int(hw_hits["epoch_idx"].iloc[0]) if len(hw_hits) else None

        rss_now, peak_now = get_rss_mb()
        max_rss_seen = max(max_rss_seen, peak_now)
        traj_elapsed = round(time.perf_counter() - t_traj, 2)

        mm_row = {"trajectory_id": tid, "n_input_epochs": n_in, "n_valid_epochs": n_valid, **mm_metrics}
        mm_rows.append(mm_row)

        prim_cc = df_f["predicted_class"].value_counts().to_dict()
        traj_summary_rows.append({
            "trajectory_id": tid,
            "input_epochs": n_in,
            "valid_epochs": n_valid,
            "dropped_or_invalid_epochs": bad_dropped,
            "duplicate_keys_input": dup_in,
            "duration_sec": err_stats["duration_sec"],
            "anchors_1hz": len(df_f),
            "mean_ehpe_m": err_stats["mean_ehpe_m"],
            "p95_ehpe_m": err_stats["p95_ehpe_m"],
            "max_ehpe_m": err_stats["max_ehpe_m"],
            "mean_sog_mps": err_stats["mean_sog_mps"],
            "set_f_highway": int(prim_cc.get("HIGHWAY", 0)),
            "set_f_service_road": int(prim_cc.get("SERVICE_ROAD", 0)),
            "set_f_urban_arterial": int(prim_cc.get("URBAN_ARTERIAL_OR_COLLECTOR", 0)),
            "set_f_uncertain": int(prim_cc.get("UNCERTAIN", 0)),
            "set_f_run_id": run_ids_by_tier["primary"],
            "set_a_sec": per_tier_sec["baseline"],
            "set_f_sec": per_tier_sec["primary"],
            "set_g_sec": per_tier_sec["secondary"],
            "total_traj_sec": traj_elapsed,
            "rss_mb_after": rss_now,
            "peak_rss_mb": peak_now,
            "v2_parity_max_diff": round(max_abs_diff, 8),
            "v2_nan_mask_mismatches": nan_mask_mismatches,
            "infinite_features": inf_count,
        })

        # Clean up per-trajectory working frames explicitly
        del sub_raw, std_df, gnss_feats, ref_sub, per_tier_pts, df_a, df_f, df_g
        gc.collect()

    # Combine full-dataset anchor frames across all 4 trajectories (30,625 anchors per model!)
    model_comp_rows: list[dict[str, Any]] = []
    osm_xtab_all: dict[str, dict[str, dict[str, int]]] = {}
    full_tier_dfs: dict[str, pd.DataFrame] = {}

    for tier in MODEL_TIERS:
        cat_df = pd.concat(all_tier_dfs[tier], ignore_index=True)
        full_tier_dfs[tier] = cat_df
        n_tot = len(cat_df)
        cc = cat_df["predicted_class"].value_counts().to_dict()
        ab = cat_df["abstention_bucket"].value_counts().to_dict()
        p_valid = cat_df["prob_highway"].dropna()
        p_sr_valid = cat_df["prob_service_road"].dropna()

        # Read-only OSM-tag agreement audit (NOT ground truth!)
        xt = pd.crosstab(cat_df["matched_highway"], cat_df["predicted_class"])
        osm_xtab_all[tier] = {str(idx): {str(col): int(xt.loc[idx, col]) for col in xt.columns} for idx in xt.index}

        mw_sub = cat_df[cat_df["matched_highway"].isin(["motorway", "motorway_link"])]
        mw_cc = mw_sub["predicted_class"].value_counts().to_dict()
        mw_audit[tier] = {
            "total_mw_and_link_anchors": int(len(mw_sub)),
            "predicted_counts": {c: int(mw_cc.get(c, 0)) for c in CLASSES},
            "prob_hw_mean": round(float(mw_sub["prob_highway"].dropna().mean()), 4) if mw_sub["prob_highway"].notna().any() else None,
            "prob_hw_median": round(float(mw_sub["prob_highway"].dropna().median()), 4) if mw_sub["prob_highway"].notna().any() else None,
            "prob_hw_p10": round(float(mw_sub["prob_highway"].dropna().quantile(0.10)), 4) if mw_sub["prob_highway"].notna().any() else None,
            "mw_only_total": int((cat_df["matched_highway"] == "motorway").sum()),
            "mw_only_highway_pred": int(((cat_df["matched_highway"] == "motorway") & (cat_df["predicted_class"] == "HIGHWAY")).sum()),
            "mw_link_total": int((cat_df["matched_highway"] == "motorway_link").sum()),
            "mw_link_highway_pred": int(((cat_df["matched_highway"] == "motorway_link") & (cat_df["predicted_class"] == "HIGHWAY")).sum()),
            "abstention_buckets_on_mw": mw_sub["abstention_bucket"].value_counts().to_dict(),
        }

        n_hw = int(cc.get("HIGHWAY", 0))
        n_sr = int(cc.get("SERVICE_ROAD", 0))
        n_art = int(cc.get("URBAN_ARTERIAL_OR_COLLECTOR", 0))
        n_unc = int(cc.get("UNCERTAIN", 0))
        model_comp_rows.append({
            "model_tier": tier,
            "model_name": TIER_SHORT[tier],
            "n_features": int(pipe.bundle_meta[tier]["n_features"]),
            "uses_osm_hw_tags": bool(pipe.bundle_meta[tier]["uses_osm_hw_tags"]),
            "total_anchors": n_tot,
            "highway_count": n_hw,
            "highway_pct": round(100.0 * n_hw / n_tot, 3),
            "service_road_count": n_sr,
            "service_road_pct": round(100.0 * n_sr / n_tot, 3),
            "urban_arterial_count": n_art,
            "urban_arterial_pct": round(100.0 * n_art / n_tot, 3),
            "uncertain_count": n_unc,
            "abstention_rate_pct": round(100.0 * n_unc / n_tot, 3),
            "unc_insufficient_features": int(ab.get("insufficient_valid_features", 0)),
            "unc_ensemble_gate": int(ab.get("ensemble_gate_or_disagreement", 0)),
            "prob_hw_valid_count": int(len(p_valid)),
            "prob_hw_mean": round(float(p_valid.mean()), 4),
            "prob_hw_std": round(float(p_valid.std()), 4),
            "prob_hw_min": round(float(p_valid.min()), 4),
            "prob_hw_p10": round(float(p_valid.quantile(0.10)), 4),
            "prob_hw_median": round(float(p_valid.median()), 4),
            "prob_hw_p75": round(float(p_valid.quantile(0.75)), 4),
            "prob_hw_p90": round(float(p_valid.quantile(0.90)), 4),
            "prob_hw_max": round(float(p_valid.max()), 4),
            "prob_sr_mean": round(float(p_sr_valid.mean()), 4),
            "total_processing_sec": round(tier_timings[tier], 2),
            "avg_sec_per_10k_epochs": round(tier_timings[tier] / (total_input_rows / 10000.0), 3),
            "note": "Unverified full-dataset predictions; NOT ground-truth accuracy.",
        })

        # Pooled distribution rows
        for cls in CLASSES:
            cnt = int(cc.get(cls, 0))
            dist_rows.append({
                "trajectory_id": "ALL_4_COMBINED",
                "model_tier": tier,
                "model_name": TIER_SHORT[tier],
                "predicted_class": cls,
                "count": cnt,
                "pct_of_anchors": round(100.0 * cnt / n_tot, 3),
            })

    # Overall pooled map-matching row
    mm_df = pd.DataFrame(mm_rows)
    tot_trans = int(mm_df["n_transitions"].sum())
    tot_sw_near = int(mm_df["road_switches_nearest"].sum())
    tot_sw_hmm = int(mm_df["road_switches_hmm"].sum())
    tot_csw_near = int(mm_df["cat_switches_nearest"].sum())
    tot_csw_hmm = int(mm_df["cat_switches_hmm"].sum())
    all_f = full_tier_dfs["primary"]
    mm_pooled = {
        "trajectory_id": "ALL_4_COMBINED",
        "n_input_epochs": int(mm_df["n_input_epochs"].sum()),
        "n_valid_epochs": int(mm_df["n_valid_epochs"].sum()),
        "n_anchors": int(mm_df["n_anchors"].sum()),
        "n_transitions": tot_trans,
        "unique_nearest_roads": int(mm_df["unique_nearest_roads"].sum()),
        "unique_hmm_roads": int(mm_df["unique_hmm_roads"].sum()),
        "nearest_hmm_override_count": int(mm_df["nearest_hmm_override_count"].sum()),
        "nearest_hmm_override_pct": round(100.0 * int(mm_df["nearest_hmm_override_count"].sum()) / max(len(all_f), 1), 3),
        "road_switches_nearest": tot_sw_near,
        "road_switches_hmm": tot_sw_hmm,
        "road_switch_rate_nearest_per_100": round(100.0 * tot_sw_near / max(tot_trans, 1), 3),
        "road_switch_rate_hmm_per_100": round(100.0 * tot_sw_hmm / max(tot_trans, 1), 3),
        "road_switch_reduction_pct": round(100.0 * (tot_sw_near - tot_sw_hmm) / tot_sw_near, 2) if tot_sw_near > 0 else 0.0,
        "cat_switches_nearest": tot_csw_near,
        "cat_switches_hmm": tot_csw_hmm,
        "cat_switch_rate_nearest_per_100": round(100.0 * tot_csw_near / max(tot_trans, 1), 3),
        "cat_switch_rate_hmm_per_100": round(100.0 * tot_csw_hmm / max(tot_trans, 1), 3),
        "cat_switch_reduction_pct": round(100.0 * (tot_csw_near - tot_csw_hmm) / tot_csw_near, 2) if tot_csw_near > 0 else 0.0,
        "nearest_snap_mean_m": round(float(all_f["nearest_snap_dist_m"].mean()), 3),
        "nearest_snap_median_m": round(float(all_f["nearest_snap_dist_m"].median()), 3),
        "nearest_snap_p95_m": round(float(np.percentile(all_f["nearest_snap_dist_m"], 95)), 3),
        "nearest_snap_max_m": round(float(all_f["nearest_snap_dist_m"].max()), 3),
        "hmm_snap_mean_m": round(float(all_f["snap_distance_m"].mean()), 3),
        "hmm_snap_median_m": round(float(all_f["snap_distance_m"].median()), 3),
        "hmm_snap_p95_m": round(float(np.percentile(all_f["snap_distance_m"], 95)), 3),
        "hmm_snap_max_m": round(float(all_f["snap_distance_m"].max()), 3),
        "hmm_conf_mean": round(float(all_f["hmm_confidence"].mean()), 4),
        "hmm_conf_median": round(float(all_f["hmm_confidence"].median()), 4),
        "hmm_conf_p10": round(float(np.percentile(all_f["hmm_confidence"], 10)), 4),
        "hmm_conf_lt_0_5_count": int((all_f["hmm_confidence"] < 0.5).sum()),
        "hmm_ambig_mean_m": round(float(all_f["ambiguity_margin_m"].mean()), 3),
        "hmm_ambig_lt_3m_count": int((all_f["ambiguity_margin_m"] < 3.0).sum()),
        "non_adjacent_switches_nearest": int(mm_df["non_adjacent_switches_nearest"].sum()),
        "non_adjacent_switches_hmm": int(mm_df["non_adjacent_switches_hmm"].sum()),
        "direct_mw_local_jumps_nearest": int(mm_df["direct_mw_local_jumps_nearest"].sum()),
        "direct_mw_local_jumps_hmm": int(mm_df["direct_mw_local_jumps_hmm"].sum()),
        "implied_speed_spikes_gt_50mps": int(mm_df["implied_speed_spikes_gt_50mps"].sum()),
    }
    mm_rows.append(mm_pooled)

    # Save CSV reports
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(model_comp_rows).to_csv(REPORTS_DIR / "step14_model_comparison.csv", index=False)
    pd.DataFrame(traj_summary_rows).to_csv(REPORTS_DIR / "step14_trajectory_summary.csv", index=False)
    pd.DataFrame(dist_rows).to_csv(REPORTS_DIR / "step14_classification_distribution.csv", index=False)
    pd.DataFrame(mm_rows).to_csv(REPORTS_DIR / "step14_map_matching_evaluation.csv", index=False)

    # Visualization 1: Classification Distribution + Set F OSM-tag Cross-Tab Heatmap
    plt.style.use("dark_background")
    cls_colors = {
        "HIGHWAY": "#38bdf8",
        "SERVICE_ROAD": "#34d399",
        "URBAN_ARTERIAL_OR_COLLECTOR": "#a78bfa",
        "UNCERTAIN": "#fbbf24",
    }
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("#0b1120")

    ax = axes[0]
    ax.set_facecolor("#0f172a")
    x_labels, bar_data = [], {c: [] for c in CLASSES}
    dist_df = pd.DataFrame(dist_rows)
    for tid in traj_ids + ["ALL_4_COMBINED"]:
        for tier, tag in (("baseline", "A"), ("primary", "F"), ("secondary", "G")):
            x_labels.append(f"{tid.replace('trajectory_', 'T').replace('ALL_4_COMBINED', 'ALL')}\n{tag}")
            sub = dist_df[(dist_df["trajectory_id"] == tid) & (dist_df["model_tier"] == tier)].set_index("predicted_class")
            for c in CLASSES:
                bar_data[c].append(float(sub.loc[c, "pct_of_anchors"]) if c in sub.index else 0.0)
    x = np.arange(len(x_labels))
    bottoms = np.zeros(len(x_labels))
    for c in CLASSES:
        vals = np.array(bar_data[c])
        ax.bar(x, vals, bottom=bottoms, color=cls_colors[c], label=c, width=0.72, edgecolor="#0b1120", linewidth=0.5)
        bottoms += vals
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=7.5)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Share of 1 Hz Anchors (%)")
    ax.set_title("Predicted Class Distribution Across All 4 Trajectories\n(A = GNSS-Only, F = Tag-Free Multi [Primary], G = OSM-Assisted)")
    for sep in [2.5, 5.5, 8.5, 11.5]:
        ax.axvline(sep, color="#475569", linestyle="--", linewidth=0.8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8)
    ax.grid(axis="y", color="#1e293b", linewidth=0.6)

    ax2 = axes[1]
    ax2.set_facecolor("#0f172a")
    xt_f = pd.crosstab(full_tier_dfs["primary"]["matched_highway"], full_tier_dfs["primary"]["predicted_class"])
    xt_f = xt_f.reindex(columns=list(CLASSES), fill_value=0)
    # Order rows by descending count, keep top 10 OSM highway tags
    xt_f = xt_f.loc[xt_f.sum(axis=1).sort_values(ascending=False).index[:10]]
    row_pct = xt_f.div(xt_f.sum(axis=1), axis=0) * 100.0
    im = ax2.imshow(row_pct.to_numpy(), cmap="Blues", aspect="auto", vmin=0, vmax=100)
    ax2.set_xticks(np.arange(len(CLASSES)))
    ax2.set_xticklabels(["HIGHWAY", "SERVICE\nROAD", "URBAN\nARTERIAL", "UNCERTAIN"], fontsize=8.5)
    ax2.set_yticks(np.arange(len(xt_f.index)))
    ax2.set_yticklabels([f"{idx} (n={int(xt_f.loc[idx].sum()):,})" for idx in xt_f.index], fontsize=8)
    for r in range(len(xt_f.index)):
        for c in range(len(CLASSES)):
            pct_v = row_pct.iloc[r, c]
            cnt_v = int(xt_f.iloc[r, c])
            txt_c = "#f8fafc" if pct_v >= 50 else "#0f172a"
            ax2.text(c, r, f"{pct_v:.1f}%\n({cnt_v:,})", ha="center", va="center", fontsize=6.8, color=txt_c)
    ax2.set_title("Set F (Primary) vs. Matched OSM Highway Tag\n(Read-Only Tag Comparison — NOT Ground-Truth Accuracy)")
    cb = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.03)
    cb.set_label("Row Share (%)")

    fig.suptitle("Step 14 Full-Trajectory Classification Audit (306,214 Epochs / 30,625 1 Hz Anchors)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(VIZ_DIR / "step14_classification_distribution.png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Visualization 2: P(HIGHWAY) Distribution, Abstention Breakdown, and Map-Matching Switch Reduction
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
    fig.patch.set_facecolor("#0b1120")

    ax = axes[0]
    ax.set_facecolor("#0f172a")
    bins = np.linspace(0, 1, 26)
    for tier, col in (("baseline", "#94a3b8"), ("primary", "#38bdf8"), ("secondary", "#34d399")):
        vals = full_tier_dfs[tier]["prob_highway"].dropna().to_numpy()
        ax.hist(vals, bins=bins, histtype="step", linewidth=1.9, color=col, label=f"{TIER_SHORT[tier]} (n={len(vals):,})")
    ax.axvline(0.35, color="#fbbf24", linestyle="--", linewidth=1.2, label="Service gate (0.35)")
    ax.axvline(0.65, color="#fbbf24", linestyle=":", linewidth=1.2, label="Highway gate (0.65)")
    ax.set_xlabel("Ensemble P(HIGHWAY)")
    ax.set_ylabel("Anchor Count")
    ax.set_title("P(HIGHWAY) Distributions\n(Valid Scored Anchors)")
    ax.legend(fontsize=7.3, frameon=False)
    ax.grid(color="#1e293b", linewidth=0.6)

    ax = axes[1]
    ax.set_facecolor("#0f172a")
    mc_df = pd.DataFrame(model_comp_rows)
    xm = np.arange(len(MODEL_TIERS))
    ins_pct = 100.0 * mc_df["unc_insufficient_features"] / mc_df["total_anchors"]
    gate_pct = 100.0 * mc_df["unc_ensemble_gate"] / mc_df["total_anchors"]
    ax.bar(xm, ins_pct, width=0.55, color="#f59e0b", label="Insufficient valid features (>20% NaN)")
    ax.bar(xm, gate_pct, bottom=ins_pct, width=0.55, color="#f43f5e", label="Ensemble gate / disagreement")
    for i, tot_u in enumerate(mc_df["abstention_rate_pct"]):
        ax.text(i, tot_u + 0.35, f"{tot_u:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels(["Set A\n(46 feats)", "Set F\n(50 feats)", "Set G\n(60 feats)"], fontsize=8.5)
    ax.set_ylabel("Abstention Rate (% of 30,625 Anchors)")
    ax.set_ylim(0, max(20.0, float(mc_df["abstention_rate_pct"].max()) * 1.28))
    ax.set_title("Abstention Causes by Model Tier")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(axis="y", color="#1e293b", linewidth=0.6)

    ax = axes[2]
    ax.set_facecolor("#0f172a")
    tlabels = [r["trajectory_id"].replace("trajectory_", "T").replace("ALL_4_COMBINED", "ALL") for r in mm_rows]
    xt = np.arange(len(tlabels))
    w = 0.36
    ax.bar(xt - w / 2, [r["road_switch_rate_nearest_per_100"] for r in mm_rows], width=w, color="#94a3b8", label="Nearest-Road (Before HMM)")
    ax.bar(xt + w / 2, [r["road_switch_rate_hmm_per_100"] for r in mm_rows], width=w, color="#38bdf8", label="HMM Viterbi")
    for i, r in enumerate(mm_rows):
        y_top = max(r["road_switch_rate_nearest_per_100"], r["road_switch_rate_hmm_per_100"])
        ax.text(i, y_top + 0.4, f"-{r['road_switch_reduction_pct']:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#34d399", fontweight="bold")
    ax.set_xticks(xt)
    ax.set_xticklabels(tlabels, fontsize=8.5)
    ax.set_ylabel("Road-ID Switches per 100 Transitions")
    ax.set_title("Full-Trajectory Road-ID Switching:\nNearest-Road Baseline vs. HMM Viterbi")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(axis="y", color="#1e293b", linewidth=0.6)

    fig.suptitle("Step 14 Model Comparison & Map-Matching Stability (Full Seattle Dataset)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(VIZ_DIR / "step14_model_comparison.png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Checksums after execution
    post_hashes = {rel: sha256_file(PROJECT_ROOT / rel) for rel in PROTECTED_FILES}
    step13_db_post = sha256_file(STEP13_DB_PATH) if STEP13_DB_PATH.is_file() else None
    hashes_unchanged = (pre_hashes == post_hashes) and (step13_db_pre == step13_db_post)

    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_end, peak_end = get_rss_mb()
    max_rss_seen = max(max_rss_seen, peak_end)
    total_sec = round(time.perf_counter() - t_all, 2)

    audit_summary = {
        "pipeline_init_sec": init_sec,
        "total_runtime_sec": total_sec,
        "total_input_rows": total_input_rows,
        "total_anchors_per_model": int(len(all_f)),
        "total_anchor_predictions_saved": int(len(all_f) * len(MODEL_TIERS)),
        "validation_db_path": VAL_DB_PATH.as_posix(),
        "validation_db_bytes": int(VAL_DB_PATH.stat().st_size),
        "peak_python_heap_mb": round(peak_py_bytes / (1024 * 1024), 2),
        "final_rss_mb": rss_end,
        "peak_rss_mb": max_rss_seen,
        "parity_report": parity_report,
        "slice_diag_t1_s0_n2500": slice_diag_t1,
        "mw_audit": mw_audit,
        "agreement_by_trajectory": agreement_rows,
        "agreement_pooled": {
            "n_anchors": int(sum(r["n_anchors"] for r in agreement_rows)),
            "agree_F_vs_A": int(sum(r["agree_F_vs_A"] for r in agreement_rows)),
            "agree_F_vs_G": int(sum(r["agree_F_vs_G"] for r in agreement_rows)),
            "agree_A_vs_G": int(sum(r["agree_A_vs_G"] for r in agreement_rows)),
            "agree_all_3": int(sum(r["agree_all_3"] for r in agreement_rows)),
        },
        "osm_xtab_all": osm_xtab_all,
        "db_classification_summary": repo.get_classification_summary(),
        "protected_hashes_unchanged": hashes_unchanged,
        "step13_db_unchanged": (step13_db_pre == step13_db_post),
        "step13_db_sha256": step13_db_post,
        "protected_sha256": post_hashes,
    }
    (REPORTS_DIR / "step14_audit_metrics.json").write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")

    print(
        f"\n=== STEP 14 COMPLETE in {total_sec}s | anchors/model={len(all_f):,} | "
        f"peak_py_heap={audit_summary['peak_python_heap_mb']} MB | peak_rss={max_rss_seen} MB | "
        f"val_db={VAL_DB_PATH.stat().st_size / (1024*1024):.2f} MB | protected_unchanged={hashes_unchanged} ===",
        flush=True,
    )
    if not hashes_unchanged:
        print("ERROR: PROTECTED FILE CHECKSUM CHANGED!", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
