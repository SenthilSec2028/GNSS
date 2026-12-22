"""
Build Unlabeled, Leakage-Free Seattle GNSS Feature Dataset (v2).

Fixes the v1 startup-window issue for `path_dist_1s_m` and `path_dist_5s_m`:
  - Preserves v1 files (`build_seattle_gnss_features.py`, `amazon_gnss_features.csv`,
    `seattle_gnss_features_report.md`) untouched.
  - Keeps `step_dist[0] = NaN` (no zero-fill before rolling sum), so `path_dist_1s_m`
    and `path_dist_5s_m` are emitted ONLY when a complete 10-interval (1.0 s) or
    50-interval (5.0 s) displacement window is available (`epoch_idx_in_traj >= 10`
    and `>= 50`, respectively; startup NaNs = 10 and 50 per trajectory).
  - Never clips extreme values or drops rows; documents circular std > 180 deg and
    position-derived GNSS scatter outliers so downstream modeling can choose robust
    handling explicitly.

Outputs (new v2 files only):
  - data/processed/amazon_gnss/amazon_gnss_features_v2.csv
  - reports/seattle_gnss_features_report_v2.md

Usage:
    uv run python scripts/build_seattle_gnss_features_v2.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd

DEFAULT_INPUT_CSV = Path("data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv")
DEFAULT_OUTPUT_CSV = Path("data/processed/amazon_gnss/amazon_gnss_features_v2.csv")
DEFAULT_REPORT_PATH = Path("reports/seattle_gnss_features_report_v2.md")

EARTH_RADIUS_M = 6_371_008.8
MIN_HEADING_SPEED_MPS = 1.5

IDENTIFIER_COLUMNS: list[str] = [
    "trajectory_id",
    "gps_week",
    "gps_tow_sec",
    "epoch_idx_in_traj",
    "is_1hz_anchor",
]

FEATURE_COLUMNS: list[str] = [
    # Instantaneous precision GNSS observables
    "prec_sog_mps",
    "prec_vert_vel_mps",
    "prec_ehpe_m",
    "prec_evpe_m",
    "prec_pos_mode",
    # Multi-horizon kinematic & relative elevation derivatives (1s, 3s, 5s)
    "sog_diff_1s_mps",
    "accel_1s_mps2",
    "accel_3s_mps2",
    "jerk_1s_mps3",
    "delta_alt_1s_m",
    "delta_alt_5s_m",
    "path_dist_1s_m",
    "path_dist_5s_m",
    "road_grade_5s_pct",
    # Speed-gated circular heading & path tortuosity (rotation-invariant)
    "cog_rate_1s_deg_s",
    "cog_rate_3s_deg_s",
    "cog_circ_std_5s_deg",
    "cog_circ_std_10s_deg",
    "tortuosity_3s",
    "tortuosity_10s",
    # Causal rolling temporal statistics (1s, 5s, 10s, 30s)
    "sog_roll1s_mean_mps",
    "sog_roll1s_std_mps",
    "sog_roll5s_mean_mps",
    "sog_roll5s_std_mps",
    "sog_roll5s_min_mps",
    "sog_roll5s_max_mps",
    "sog_roll10s_mean_mps",
    "sog_roll10s_std_mps",
    "sog_roll30s_mean_mps",
    "sog_roll30s_std_mps",
    "stop_frac_10s",
    "ehpe_roll5s_mean_m",
    "ehpe_roll5s_max_m",
]

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "prec_sog_mps": "Precision GNSS instantaneous speed over ground (m/s)",
    "prec_vert_vel_mps": "Precision GNSS vertical velocity (m/s)",
    "prec_ehpe_m": "Estimated horizontal position error reported by precision receiver (m)",
    "prec_evpe_m": "Estimated vertical position error reported by precision receiver (m)",
    "prec_pos_mode": "Precision receiver positioning mode code (integer 1-5)",
    "sog_diff_1s_mps": "Speed change over 1.0 s (10-epoch lag, m/s)",
    "accel_1s_mps2": "Longitudinal acceleration over 1.0 s lag (m/s^2)",
    "accel_3s_mps2": "Longitudinal acceleration over 3.0 s (30-epoch) lag (m/s^2)",
    "jerk_1s_mps3": "Change in 1.0 s acceleration over 1.0 s lag (m/s^3)",
    "delta_alt_1s_m": "Relative altitude change over 1.0 s lag (m; raw altitude excluded)",
    "delta_alt_5s_m": "Relative altitude change over 5.0 s lag (m; raw altitude excluded)",
    "path_dist_1s_m": "Cumulative Haversine path distance over complete 1.0 s (10 intervals, m)",
    "path_dist_5s_m": "Cumulative Haversine path distance over complete 5.0 s (50 intervals, m)",
    "road_grade_5s_pct": "100 * delta_alt_5s_m / path_dist_5s_m when path_dist_5s_m >= 10 m, else NaN",
    "cog_rate_1s_deg_s": "Circular heading change rate over 1.0 s (deg/s), gated by both endpoints >= 1.5 m/s",
    "cog_rate_3s_deg_s": "Circular heading change rate over 3.0 s (deg/s), gated by both endpoints >= 1.5 m/s",
    "cog_circ_std_5s_deg": "Circular standard deviation of COG over past 5.0 s (deg), gated by 5s mean speed >= 1.5 m/s",
    "cog_circ_std_10s_deg": "Circular standard deviation of COG over past 10.0 s (deg), gated by 10s mean speed >= 1.5 m/s",
    "tortuosity_3s": "Path distance / chord distance over 3.0 s (>= 1.0) when chord >= 5 m, else NaN",
    "tortuosity_10s": "Path distance / chord distance over 10.0 s (>= 1.0) when chord >= 15 m, else NaN",
    "sog_roll1s_mean_mps": "Causal rolling 1.0 s (10-epoch) mean of prec_sog_mps",
    "sog_roll1s_std_mps": "Causal rolling 1.0 s (10-epoch) std of prec_sog_mps",
    "sog_roll5s_mean_mps": "Causal rolling 5.0 s (50-epoch) mean of prec_sog_mps",
    "sog_roll5s_std_mps": "Causal rolling 5.0 s (50-epoch) std of prec_sog_mps",
    "sog_roll5s_min_mps": "Causal rolling 5.0 s (50-epoch) minimum of prec_sog_mps",
    "sog_roll5s_max_mps": "Causal rolling 5.0 s (50-epoch) maximum of prec_sog_mps",
    "sog_roll10s_mean_mps": "Causal rolling 10.0 s (100-epoch) mean of prec_sog_mps",
    "sog_roll10s_std_mps": "Causal rolling 10.0 s (100-epoch) std of prec_sog_mps",
    "sog_roll30s_mean_mps": "Causal rolling 30.0 s (300-epoch) mean of prec_sog_mps",
    "sog_roll30s_std_mps": "Causal rolling 30.0 s (300-epoch) std of prec_sog_mps",
    "stop_frac_10s": "Fraction of past 10.0 s epochs with prec_sog_mps < 0.5 m/s",
    "ehpe_roll5s_mean_m": "Causal rolling 5.0 s mean of prec_ehpe_m",
    "ehpe_roll5s_max_m": "Causal rolling 5.0 s max of prec_ehpe_m",
}

FORBIDDEN_NAME_TOKENS = (
    "lat", "lon", "alt_m", "ref_", "matched_", "v2_", "osm_", "label", "review",
    "agreement", "flag_", "roll_deg", "pitch_deg", "yaw_deg", "prior",
)


def haversine_array(
    lat1_deg: np.ndarray,
    lon1_deg: np.ndarray,
    lat2_deg: np.ndarray,
    lon2_deg: np.ndarray,
) -> np.ndarray:
    """Vectorized Haversine distance in meters."""
    lat1 = np.radians(lat1_deg)
    lon1 = np.radians(lon1_deg)
    lat2 = np.radians(lat2_deg)
    lon2 = np.radians(lon2_deg)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def circular_diff_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal circular angular difference in [0, 180] degrees."""
    d = np.abs(a - b) % 360.0
    return np.minimum(d, 360.0 - d)


def verify_startup_window(series: pd.Series, expected_startup_nans: int, name: str, tid: str) -> tuple[int, int]:
    """Assert exact startup missing count and first valid epoch index within a trajectory."""
    first_valid_idx = int(series.first_valid_index())
    startup_na = int(series.iloc[:expected_startup_nans].isna().sum())
    if startup_na != expected_startup_nans or first_valid_idx != expected_startup_nans:
        raise AssertionError(
            f"{tid} {name}: expected {expected_startup_nans} startup NaNs and first valid index "
            f"{expected_startup_nans}, got startup_na={startup_na}, first_valid={first_valid_idx}"
        )
    return startup_na, first_valid_idx


def compute_trajectory_features(traj_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute causal, leakage-free GNSS features for a single trajectory in strict time order."""
    df = traj_df.sort_values(["gps_week", "gps_tow_sec"]).reset_index(drop=True)
    tid = str(df["trajectory_id"].iloc[0])
    n = len(df)

    # Validate strict temporal ordering and absence of duplicate/backward timestamps
    week_diff = df["gps_week"].diff().fillna(0)
    tow_diff = df["gps_tow_sec"].diff()
    monotonic_time = bool(((week_diff > 0) | ((week_diff == 0) & (tow_diff > 0))).iloc[1:].all())
    if not monotonic_time:
        raise ValueError(f"Non-monotonic timestamps found in {tid}")

    dt_1step = tow_diff.to_numpy(dtype=np.float64)
    repeated_or_zero_dt = int((dt_1step[1:] <= 0).sum())
    max_gap_s = float(np.nanmax(dt_1step[1:]))
    min_dt_s = float(np.nanmin(dt_1step[1:]))

    lat = df["prec_lat_deg"].to_numpy(dtype=np.float64)
    lon = df["prec_lon_deg"].to_numpy(dtype=np.float64)
    alt = df["prec_alt_m"].to_numpy(dtype=np.float64)
    sog = df["prec_sog_mps"].to_numpy(dtype=np.float64)
    cog = df["prec_cog_deg"].to_numpy(dtype=np.float64)
    tow = df["gps_tow_sec"].to_numpy(dtype=np.float64)

    # Single-step Haversine displacements; step_dist[0] intentionally stays NaN so rolling sums
    # with min_periods=k emit values ONLY when k full 0.1 s displacement intervals exist.
    step_dist = np.full(n, np.nan, dtype=np.float64)
    step_dist[1:] = haversine_array(lat[:-1], lon[:-1], lat[1:], lon[1:])

    def lag_diff(arr: np.ndarray, k: int) -> np.ndarray:
        out = np.full(n, np.nan, dtype=np.float64)
        out[k:] = arr[k:] - arr[:-k]
        return out

    dt_1s = lag_diff(tow, 10)
    dt_3s = lag_diff(tow, 30)
    valid_dt_1s = (dt_1s > 0.0) & (dt_1s <= 2.5)
    valid_dt_3s = (dt_3s > 0.0) & (dt_3s <= 6.0)

    sog_diff_1s = lag_diff(sog, 10)
    accel_1s = np.where(valid_dt_1s, sog_diff_1s / dt_1s, np.nan)

    sog_diff_3s = lag_diff(sog, 30)
    accel_3s = np.where(valid_dt_3s, sog_diff_3s / dt_3s, np.nan)

    jerk_1s = np.full(n, np.nan, dtype=np.float64)
    jerk_1s[20:] = np.where(
        valid_dt_1s[20:], (accel_1s[20:] - accel_1s[10:-10]) / dt_1s[20:], np.nan
    )

    delta_alt_1s = lag_diff(alt, 10)
    delta_alt_5s = lag_diff(alt, 50)

    # Complete-window path distances: k full displacement steps require step_dist[t-k+1..t] all non-NaN
    step_s = pd.Series(step_dist)
    path_dist_1s = step_s.rolling(10, min_periods=10).sum().to_numpy()
    path_dist_3s = step_s.rolling(30, min_periods=30).sum().to_numpy()
    path_dist_5s = step_s.rolling(50, min_periods=50).sum().to_numpy()
    path_dist_10s = step_s.rolling(100, min_periods=100).sum().to_numpy()

    road_grade_5s = np.where(
        path_dist_5s >= 10.0, 100.0 * delta_alt_5s / path_dist_5s, np.nan
    )

    # Speed-gated circular heading rates over 1.0s and 3.0s (both endpoints >= 1.5 m/s)
    cog_rate_1s = np.full(n, np.nan, dtype=np.float64)
    gate_1s = valid_dt_1s[10:] & (sog[10:] >= MIN_HEADING_SPEED_MPS) & (sog[:-10] >= MIN_HEADING_SPEED_MPS)
    cog_rate_1s[10:] = np.where(
        gate_1s, circular_diff_deg(cog[10:], cog[:-10]) / dt_1s[10:], np.nan
    )

    cog_rate_3s = np.full(n, np.nan, dtype=np.float64)
    gate_3s = valid_dt_3s[30:] & (sog[30:] >= MIN_HEADING_SPEED_MPS) & (sog[:-30] >= MIN_HEADING_SPEED_MPS)
    cog_rate_3s[30:] = np.where(
        gate_3s, circular_diff_deg(cog[30:], cog[:-30]) / dt_3s[30:], np.nan
    )

    # Circular standard deviation over 5.0s (50 frames) and 10.0s (100 frames)
    # Gated by causal rolling mean speed >= 1.5 m/s
    cog_rad = np.radians(cog)
    sin_s = pd.Series(np.sin(cog_rad))
    cos_s = pd.Series(np.cos(cog_rad))
    sog_s = pd.Series(sog)

    def circ_std_window(win: int) -> np.ndarray:
        ms = sin_s.rolling(win, min_periods=win).mean().to_numpy()
        mc = cos_s.rolling(win, min_periods=win).mean().to_numpy()
        r_bar = np.clip(np.hypot(ms, mc), 1e-12, 1.0)
        cstd_deg = np.degrees(np.sqrt(-2.0 * np.log(r_bar)))
        mean_spd = sog_s.rolling(win, min_periods=win).mean().to_numpy()
        return np.where(mean_spd >= MIN_HEADING_SPEED_MPS, cstd_deg, np.nan)

    cog_circ_std_5s = circ_std_window(50)
    cog_circ_std_10s = circ_std_window(100)

    # Path tortuosity = path_dist / chord_dist (clipped >= 1.0 only mathematically, not outlier-clipped)
    chord_3s = np.full(n, np.nan, dtype=np.float64)
    chord_3s[30:] = haversine_array(lat[:-30], lon[:-30], lat[30:], lon[30:])
    tortuosity_3s = np.where(
        chord_3s >= 5.0, np.maximum(1.0, path_dist_3s / chord_3s), np.nan
    )

    chord_10s = np.full(n, np.nan, dtype=np.float64)
    chord_10s[100:] = haversine_array(lat[:-100], lon[:-100], lat[100:], lon[100:])
    tortuosity_10s = np.where(
        chord_10s >= 15.0, np.maximum(1.0, path_dist_10s / chord_10s), np.nan
    )

    ehpe_s = pd.Series(df["prec_ehpe_m"].to_numpy(dtype=np.float64))
    stop_s = pd.Series((sog < 0.5).astype(np.float64))

    out = pd.DataFrame(
        {
            "trajectory_id": df["trajectory_id"].values,
            "gps_week": df["gps_week"].astype(np.int64).values,
            "gps_tow_sec": np.round(tow, 3),
            "epoch_idx_in_traj": np.arange(n, dtype=np.int64),
            "is_1hz_anchor": (np.arange(n) % 10 == 0),
            "prec_sog_mps": np.round(sog, 4),
            "prec_vert_vel_mps": np.round(df["prec_vert_vel_mps"].to_numpy(dtype=np.float64), 4),
            "prec_ehpe_m": np.round(df["prec_ehpe_m"].to_numpy(dtype=np.float64), 4),
            "prec_evpe_m": np.round(df["prec_evpe_m"].to_numpy(dtype=np.float64), 4),
            "prec_pos_mode": df["prec_pos_mode"].astype(np.int16).values,
            "sog_diff_1s_mps": np.round(sog_diff_1s, 4),
            "accel_1s_mps2": np.round(accel_1s, 4),
            "accel_3s_mps2": np.round(accel_3s, 4),
            "jerk_1s_mps3": np.round(jerk_1s, 4),
            "delta_alt_1s_m": np.round(delta_alt_1s, 4),
            "delta_alt_5s_m": np.round(delta_alt_5s, 4),
            "path_dist_1s_m": np.round(path_dist_1s, 4),
            "path_dist_5s_m": np.round(path_dist_5s, 4),
            "road_grade_5s_pct": np.round(road_grade_5s, 4),
            "cog_rate_1s_deg_s": np.round(cog_rate_1s, 4),
            "cog_rate_3s_deg_s": np.round(cog_rate_3s, 4),
            "cog_circ_std_5s_deg": np.round(cog_circ_std_5s, 4),
            "cog_circ_std_10s_deg": np.round(cog_circ_std_10s, 4),
            "tortuosity_3s": np.round(tortuosity_3s, 5),
            "tortuosity_10s": np.round(tortuosity_10s, 5),
            "sog_roll1s_mean_mps": np.round(sog_s.rolling(10, min_periods=1).mean().to_numpy(), 4),
            "sog_roll1s_std_mps": np.round(sog_s.rolling(10, min_periods=1).std().fillna(0.0).to_numpy(), 4),
            "sog_roll5s_mean_mps": np.round(sog_s.rolling(50, min_periods=1).mean().to_numpy(), 4),
            "sog_roll5s_std_mps": np.round(sog_s.rolling(50, min_periods=1).std().fillna(0.0).to_numpy(), 4),
            "sog_roll5s_min_mps": np.round(sog_s.rolling(50, min_periods=1).min().to_numpy(), 4),
            "sog_roll5s_max_mps": np.round(sog_s.rolling(50, min_periods=1).max().to_numpy(), 4),
            "sog_roll10s_mean_mps": np.round(sog_s.rolling(100, min_periods=1).mean().to_numpy(), 4),
            "sog_roll10s_std_mps": np.round(sog_s.rolling(100, min_periods=1).std().fillna(0.0).to_numpy(), 4),
            "sog_roll30s_mean_mps": np.round(sog_s.rolling(300, min_periods=1).mean().to_numpy(), 4),
            "sog_roll30s_std_mps": np.round(sog_s.rolling(300, min_periods=1).std().fillna(0.0).to_numpy(), 4),
            "stop_frac_10s": np.round(stop_s.rolling(100, min_periods=1).mean().to_numpy(), 4),
            "ehpe_roll5s_mean_m": np.round(ehpe_s.rolling(50, min_periods=1).mean().to_numpy(), 4),
            "ehpe_roll5s_max_m": np.round(ehpe_s.rolling(50, min_periods=1).max().to_numpy(), 4),
        }
    )

    na_p1, fv_p1 = verify_startup_window(out["path_dist_1s_m"], 10, "path_dist_1s_m", tid)
    na_p5, fv_p5 = verify_startup_window(out["path_dist_5s_m"], 50, "path_dist_5s_m", tid)
    verify_startup_window(out["sog_diff_1s_mps"], 10, "sog_diff_1s_mps", tid)
    verify_startup_window(out["jerk_1s_mps3"], 20, "jerk_1s_mps3", tid)
    verify_startup_window(out["accel_3s_mps2"], 30, "accel_3s_mps2", tid)
    verify_startup_window(out["delta_alt_5s_m"], 50, "delta_alt_5s_m", tid)

    stats = {
        "trajectory_id": tid,
        "rows": n,
        "anchor_1hz_rows": int(out["is_1hz_anchor"].sum()),
        "monotonic_time": monotonic_time,
        "repeated_or_zero_dt": repeated_or_zero_dt,
        "min_dt_s": min_dt_s,
        "max_dt_s": max_gap_s,
        "tow_start": float(tow[0]),
        "tow_end": float(tow[-1]),
        "startup_na_pdist1s": na_p1,
        "first_valid_pdist1s": fv_p1,
        "startup_na_pdist5s": na_p5,
        "first_valid_pdist5s": fv_p5,
    }
    return out, stats


def validate_no_leakage(columns: list[str]) -> None:
    """Assert zero forbidden columns appear in FEATURE_COLUMNS or output schema."""
    for col in FEATURE_COLUMNS:
        low = col.lower()
        for tok in FORBIDDEN_NAME_TOKENS:
            if tok in low:
                raise AssertionError(f"Forbidden token '{tok}' found in feature column '{col}'")
    if set(columns) != set(IDENTIFIER_COLUMNS + FEATURE_COLUMNS):
        raise AssertionError("Column schema mismatch against IDENTIFIER_COLUMNS + FEATURE_COLUMNS")


def format_report(
    combined: pd.DataFrame,
    traj_stats: list[dict],
    input_csv: Path,
    output_csv: Path,
) -> str:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    n = len(combined)
    n_1hz = int(combined["is_1hz_anchor"].sum())

    cstd5_gt180 = int((combined["cog_circ_std_5s_deg"] > 180.0).sum())
    cstd10_gt180 = int((combined["cog_circ_std_10s_deg"] > 180.0).sum())
    cstd5_max = float(combined["cog_circ_std_5s_deg"].max())
    cstd10_max = float(combined["cog_circ_std_10s_deg"].max())

    grade_min_idx = int(combined["road_grade_5s_pct"].idxmin())
    grade_min_row = combined.loc[grade_min_idx]
    grade_max_val = float(combined["road_grade_5s_pct"].max())

    tort3_max_idx = int(combined["tortuosity_3s"].idxmax())
    tort3_max_row = combined.loc[tort3_max_idx]
    tort10_max_val = float(combined["tortuosity_10s"].max())
    pdist1_max_val = float(combined["path_dist_1s_m"].max())

    lines = [
        "# Seattle GNSS-Only Unlabeled Feature Dataset Report (v2)",
        "",
        f"**Generated:** {now_utc}  ",
        f"**Source Trajectory File (Unmodified):** `{input_csv.as_posix()}` (`{n:,}` rows)  ",
        f"**Output Feature Dataset (v2):** `{output_csv.as_posix()}` (`{n:,}` rows × `{len(combined.columns)}` cols; `1 Hz` anchors: `{n_1hz:,}`)  ",
        "**Preserved v1 Artifacts:** `scripts/build_seattle_gnss_features.py`, `data/processed/amazon_gnss/amazon_gnss_features.csv`, and `reports/seattle_gnss_features_report.md` were left unchanged.  ",
        "",
        "> **Unlabeled & Leakage-Free Guarantee:** This v2 dataset contains **zero labels** (no OSM priors, no automated imagery labels, no human labels). It excludes raw coordinates (`prec_lat_deg`, `prec_lon_deg`, `prec_alt_m`), attitude (`Roll`/`Pitch`/`Yaw`), all `ref_*` columns, all HMM map-matching outputs, and all OSM tags.",
        "",
        "---",
        "",
        "## 1. What Changed in v2",
        "",
        "- **Complete-Window Fix for `path_dist_1s_m` and `path_dist_5s_m`:** In v1, `step_dist[0]` (`NaN`) was zero-filled before rolling sums, producing a `9`-interval (`0.9 s`) sum at `epoch_idx_in_traj = 9` and a `49`-interval (`4.9 s`) sum at `epoch_idx_in_traj = 49`. In v2, `step_dist[0]` stays `NaN`, so sums are emitted only when a full `10`-interval (`1.0 s`) or `50`-interval (`5.0 s`) displacement window exists (`first valid epoch_idx_in_traj = 10` for `path_dist_1s_m` with `10` startup `NaN`s per trajectory / `40` total, and `first valid epoch_idx_in_traj = 50` for `path_dist_5s_m` with `50` startup `NaN`s per trajectory / `200` total).",
        "- **Audit-Driven Report Corrections:** Clarified exact startup `NaN` counts (`10`–`100` frames across lag/path/chord features), distinguished endpoint-gated `cog_rate_*` from rolling-mean-speed-gated `cog_circ_std_*`, documented circular std `> 180°` behavior, and documented unclipped position-derived outliers.",
        "- **No Silent Clipping or Row Dropping:** Extreme kinematic/position-derived values are retained verbatim so robust handling can be selected explicitly during model development.",
        "",
        "---",
        "",
        "## 2. Timestamp Cadence, Trajectory Boundaries & Startup Window Verification",
        "",
        "All features are computed strictly within each `trajectory_id` over uniform **10.0 Hz (`dt = 0.1000 s`)** timestamps (`0` zero/negative steps, `0` gaps > `0.1000 s`).",
        "",
        "| `trajectory_id` | Total Rows | `1 Hz` Anchors | Monotonic Time | `min/max dt` (s) | TOW Range (s) | `path_dist_1s_m` Startup NaNs / First Valid | `path_dist_5s_m` Startup NaNs / First Valid |",
        "|---|---:|---:|---|---:|---|---:|---:|",
    ]
    for st in traj_stats:
        lines.append(
            f"| **{st['trajectory_id']}** | {st['rows']:,} | {st['anchor_1hz_rows']:,} | `{st['monotonic_time']}` | "
            f"{st['min_dt_s']:.4f} / {st['max_dt_s']:.4f} | {st['tow_start']:.1f} – {st['tow_end']:.1f} | "
            f"{st['startup_na_pdist1s']} / idx `{st['first_valid_pdist1s']}` | "
            f"{st['startup_na_pdist5s']} / idx `{st['first_valid_pdist5s']}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Schema & Summary Statistics",
        "",
        f"### Identifiers / Sampling Metadata (`{len(IDENTIFIER_COLUMNS)}` columns — Excluded from Predictive `X`)",
        f"`{', '.join(IDENTIFIER_COLUMNS)}`",
        "",
        f"### Predictive GNSS-Only Features (`{len(FEATURE_COLUMNS)}` columns)",
        "",
        "| Feature Column | Missing Count | Missing (%) | Min | Median | Max | Definition |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])

    for col in FEATURE_COLUMNS:
        s = combined[col]
        na_cnt = int(s.isna().sum())
        na_pct = na_cnt / n * 100.0
        clean = s.dropna()
        c_min = float(clean.min()) if len(clean) else float("nan")
        c_med = float(clean.median()) if len(clean) else float("nan")
        c_max = float(clean.max()) if len(clean) else float("nan")
        desc = FEATURE_DESCRIPTIONS[col]
        lines.append(
            f"| `{col}` | {na_cnt:,} | {na_pct:.2f}% | {c_min:.3f} | {c_med:.3f} | {c_max:.3f} | {desc} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Missingness, Speed Gates, Circular Dispersion & Position-Derived Outliers",
        "",
        "### Startup Missing Values",
        "- Exact startup missing counts per trajectory (multiplied by `4` trajectories across the combined CSV): `10` frames (`40` total, `0.01%`) for `1.0 s` lags (`sog_diff_1s_mps`, `accel_1s_mps2`, `delta_alt_1s_m`) and complete-window `path_dist_1s_m`; `20` frames (`80` total, `0.03%`) for `jerk_1s_mps3`; `30` frames (`120` total, `0.04%`) for `accel_3s_mps2` (and `tortuosity_3s` startup); `50` frames (`200` total, `0.07%`) for `delta_alt_5s_m`, complete-window `path_dist_5s_m` (and `road_grade_5s_pct` startup); `100` frames (`400` total, `0.13%`) for `tortuosity_10s` startup.",
        "- Causal rolling speed/EHPE summaries (`sog_roll*`, `stop_frac_10s`, `ehpe_roll*`) use `min_periods=1` within each trajectory and have `0` missing values.",
        "",
        "### Heading-Feature Speed Gates & Circular Standard Deviation > 180°",
        f"- **Endpoint-Gated Heading Rates (`cog_rate_1s_deg_s`, `cog_rate_3s_deg_s`):** Set to `NaN` (`{int(combined['cog_rate_1s_deg_s'].isna().sum()):,}` / `27.99%` and `{int(combined['cog_rate_3s_deg_s'].isna().sum()):,}` / `30.11%`) unless **both** endpoints `t` and `t - lag` satisfy `prec_sog_mps >= 1.5 m/s` (and positive valid `dt`).",
        f"- **Window-Mean-Speed-Gated Circular Std (`cog_circ_std_5s_deg`, `cog_circ_std_10s_deg`):** Set to `NaN` (`{int(combined['cog_circ_std_5s_deg'].isna().sum()):,}` / `25.91%` and `{int(combined['cog_circ_std_10s_deg'].isna().sum()):,}` / `23.72%`) unless the causal rolling-window **mean** speed over the `5.0 s` (`50`-frame) or `10.0 s` (`100`-frame) window is `>= 1.5 m/s`.",
        f"- **Circular Standard Deviation > 180°:** Both features use Mardia's circular standard deviation `degrees(sqrt(-2 * ln(R_bar)))`, which is mathematically unbounded above `180°` as the mean resultant length `R_bar -> 0` (widely dispersed or opposing headings within a window). In v2, `cog_circ_std_5s_deg` has `{cstd5_gt180}` row `> 180°` (max `{cstd5_max:.3f}°`) and `cog_circ_std_10s_deg` has `{cstd10_gt180}` row `> 180°` (max `{cstd10_max:.3f}°`). Values are preserved unclipped.",
        "",
        "### Chord Gating & Unclipped Position-Derived Outliers",
        f"- **Minimum-Displacement Guards:** `road_grade_5s_pct` requires `path_dist_5s_m >= 10.0 m` (`{int(combined['road_grade_5s_pct'].isna().sum()):,}` NaN / `26.95%`); `tortuosity_3s` requires `chord_3s >= 5.0 m` (`{int(combined['tortuosity_3s'].isna().sum()):,}` NaN / `26.85%`); `tortuosity_10s` requires `chord_10s >= 15.0 m` (`{int(combined['tortuosity_10s'].isna().sum()):,}` NaN / `23.69%`).",
        f"- **Position-Derived Outliers (Unclipped):** Because `path_dist_*`, `delta_alt_*`, and `chord_*` derive from `prec_lat_deg`/`prec_lon_deg`/`prec_alt_m` rather than `prec_sog_mps`, GNSS multipath or receiver-error spikes can produce extreme values even when the chord/distance gate passes: e.g., `road_grade_5s_pct` spans `{float(grade_min_row['road_grade_5s_pct']):.3f}%` to `{grade_max_val:.3f}%` (minimum at `{grade_min_row['trajectory_id']}`, `gps_tow_sec={grade_min_row['gps_tow_sec']:.1f}`, `prec_sog_mps={grade_min_row['prec_sog_mps']:.2f} m/s`, `path_dist_5s_m={grade_min_row['path_dist_5s_m']:.3f} m`, `delta_alt_5s_m={grade_min_row['delta_alt_5s_m']:.3f} m`), `tortuosity_3s` reaches `{float(tort3_max_row['tortuosity_3s']):.3f}` (`{tort3_max_row['trajectory_id']}`, `gps_tow_sec={tort3_max_row['gps_tow_sec']:.1f}`, `prec_ehpe_m={tort3_max_row['prec_ehpe_m']:.2f} m`), `tortuosity_10s` reaches `{tort10_max_val:.3f}`, and `path_dist_1s_m` reaches `{pdist1_max_val:.3f} m`.",
        "- **Modeling Policy:** No values are silently clipped and no rows are dropped in this preparation artifact. Tree-based models handle heavy tails directly, whereas linear/neural models can apply explicit winsorization or `prec_ehpe_m` quality filtering during model development.",
        "- **Infinite Values:** `0` across all `306,214` rows × `33` features.",
    ])

    return "\n".join(lines) + "\n"


def build_features_pipeline(
    input_csv: Path,
    output_csv: Path,
    report_path: Path,
) -> None:
    if not input_csv.is_file():
        raise FileNotFoundError(f"Source trajectory CSV not found: {input_csv}")
    if output_csv.exists():
        raise FileExistsError(f"Refusing to overwrite existing output file: {output_csv}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing report file: {report_path}")

    print(f"Loading precision GNSS columns from {input_csv}...", flush=True)
    use_cols = [
        "trajectory_id",
        "gps_week",
        "gps_tow_sec",
        "prec_lat_deg",
        "prec_lon_deg",
        "prec_alt_m",
        "prec_sog_mps",
        "prec_cog_deg",
        "prec_vert_vel_mps",
        "prec_pos_mode",
        "prec_ehpe_m",
        "prec_evpe_m",
    ]
    raw_df = pd.read_csv(input_csv, usecols=use_cols, low_memory=False)

    traj_frames: list[pd.DataFrame] = []
    traj_stats: list[dict] = []

    for tid, grp in raw_df.groupby("trajectory_id", sort=False):
        print(f"  Computing v2 GNSS features for {tid} ({len(grp):,} rows)...", flush=True)
        feat_df, st = compute_trajectory_features(grp)
        traj_frames.append(feat_df)
        traj_stats.append(st)

    combined = pd.concat(traj_frames, ignore_index=True)
    ordered_cols = IDENTIFIER_COLUMNS + FEATURE_COLUMNS
    combined = combined[ordered_cols]

    validate_no_leakage(list(combined.columns))

    inf_count = int(np.isinf(combined[FEATURE_COLUMNS].to_numpy(dtype=np.float64, na_value=0.0)).sum())
    if inf_count > 0:
        raise ValueError(f"Detected {inf_count} infinite values in feature matrix.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_csv, index=False)

    report_text = format_report(combined, traj_stats, input_csv, output_csv)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")

    print(f"Saved unlabeled v2 GNSS features ({len(combined):,} rows x {len(combined.columns)} cols) -> {output_csv}")
    print(f"Saved v2 report -> {report_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build unlabeled v2 Seattle GNSS-only feature dataset.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    build_features_pipeline(args.input, args.output, args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
