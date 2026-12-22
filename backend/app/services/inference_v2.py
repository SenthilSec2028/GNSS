"""
Step 15 Missingness-Aware Inference & Transparent Road-Taxonomy Display Layer.

Wraps the UNMODIFIED frozen Step 12 ensemble bundles (`ml/models/*.joblib`) and
reuses `scripts/predict_road_class.py` rules directly without changing any model
weights, thresholds (`min_agreement=4`, `prob_highway_min=0.65`, `prob_service_max=0.35`),
or `scripts/predict_road_class.py` itself.

Key guarantees:
  1. Distinguishes **expected physical low-speed / minimal-displacement gated NaNs**
     (computed directly from actual epoch speed/displacement windows) from
     **startup incomplete windows** (`epoch_idx < 100`) and **unexpected missing
     sensor data** (e.g., missing `prec_cog_deg` while moving >= 1.5 m/s, missing
     `prec_ehpe_m`, missing `prec_sog_mps`, or NaNs when gates were satisfied).
  2. Preserves exact frozen `MAX_MISSING_FRACTION = 0.20` on unexpected missingness
     and startup incomplete windows — never weakens sensor-failure protection.
  3. Caps confidence at `"medium"` when any expected low-speed gated feature had
     to be filled by the frozen pipeline's internal `SimpleImputer(strategy="median")`.
  4. Preserves original ML output (`raw_ml_class`, `prob_highway`, `prob_service_road`,
     `model_agreement_count`) separately from the transparent OSM-based display
     category (`display_class`), mapping `residential`/`living_street` away from
     `SERVICE_ROAD` into `LOCAL_STREET` (and non-service arterial links/`unclassified`
     away from `SERVICE_ROAD` into `OTHER_ROAD`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

import sys
from pathlib import Path

from app.config import PROJECT_ROOT

SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_seattle_gnss_features_v2 import MIN_HEADING_SPEED_MPS, haversine_array  # noqa: E402
from predict_road_class import (  # noqa: E402
    ART,
    CORE_REQUIRED_NONNULL,
    HW,
    MAX_MISSING_FRACTION,
    SR,
    UNC,
    is_urban_arterial_context,
)

LOCAL_STREET = "LOCAL_STREET"
OTHER_ROAD = "OTHER_ROAD"
STARTUP_EPOCH_THRESHOLD = 100

RESIDENTIAL_OSM_TAGS = {"residential", "living_street"}
OTHER_NON_SERVICE_OSM_TAGS = {"unclassified", "road", "primary_link", "secondary_link", "tertiary_link"}

GATED_FEATURES = (
    "cog_rate_1s_deg_s",
    "cog_rate_3s_deg_s",
    "cog_circ_std_5s_deg",
    "cog_circ_std_10s_deg",
    "road_grade_5s_pct",
    "tortuosity_3s",
    "tortuosity_10s",
    "cog_consistency_5s_10s",
    "cog_rate_ratio_1s_3s",
    "straightness_10s",
    "cog_rate_p90_10s_deg_s",
)


def compute_expected_gate_masks(df: pd.DataFrame, anchor_idx: np.ndarray) -> dict[str, Any]:
    """
    Compute exact physical gate-suppressed boolean masks at each anchor index using
    only the raw precision GNSS trajectory (independent of whether a feature is NaN).

    A True entry for feature `f` at anchor `k` means:
      "At this epoch, the vehicle's physical motion did NOT satisfy the mathematical
       minimum-speed or minimum-displacement gate for `f`, AND `epoch_idx >= 100`
       (post-startup), AND the underlying raw sensor channel(s) required to evaluate
       the gate were NOT missing."
    """
    n = len(df)
    lat = df["prec_lat_deg"].to_numpy(dtype=np.float64)
    lon = df["prec_lon_deg"].to_numpy(dtype=np.float64)
    alt = df["prec_alt_m"].to_numpy(dtype=np.float64)
    sog = df["prec_sog_mps"].to_numpy(dtype=np.float64)
    cog = df["prec_cog_deg"].to_numpy(dtype=np.float64)
    tow = df["gps_tow_sec"].to_numpy(dtype=np.float64)

    # Single-step displacements & complete 5 s path distance
    step_dist = np.full(n, np.nan, dtype=np.float64)
    step_dist[1:] = haversine_array(lat[:-1], lon[:-1], lat[1:], lon[1:])
    path_dist_5s = pd.Series(step_dist).rolling(50, min_periods=50).sum().to_numpy()

    chord_3s = np.full(n, np.nan, dtype=np.float64)
    if n > 30:
        chord_3s[30:] = haversine_array(lat[:-30], lon[:-30], lat[30:], lon[30:])
    chord_10s = np.full(n, np.nan, dtype=np.float64)
    if n > 100:
        chord_10s[100:] = haversine_array(lat[:-100], lon[:-100], lat[100:], lon[100:])

    sog_s = pd.Series(sog)
    mean_sog_5s = sog_s.rolling(50, min_periods=50).mean().to_numpy()
    mean_sog_10s = sog_s.rolling(100, min_periods=100).mean().to_numpy()

    # Valid-dt flags mirroring build_seattle_gnss_features_v2
    dt_1s = np.full(n, np.nan, dtype=np.float64)
    dt_3s = np.full(n, np.nan, dtype=np.float64)
    if n > 10:
        dt_1s[10:] = tow[10:] - tow[:-10]
    if n > 30:
        dt_3s[30:] = tow[30:] - tow[:-30]
    valid_dt_1s = (dt_1s > 0.0) & (dt_1s <= 2.5)
    valid_dt_3s = (dt_3s > 0.0) & (dt_3s <= 6.0)

    # Underlying sensor presence check (if raw cog/alt is NaN, NEVER excuse it as low-speed gated!)
    cog_present = ~np.isnan(cog)
    alt_present = ~np.isnan(alt)
    sog_present = ~np.isnan(sog)

    # Per-epoch valid gate_1s count in trailing [t-100..t] (needed for cog_rate_p90_10s_deg_s)
    gate_1s_ok = np.zeros(n, dtype=np.int32)
    if n > 10:
        gate_1s_ok[10:] = (
            valid_dt_1s[10:]
            & sog_present[10:]
            & sog_present[:-10]
            & (sog[10:] >= MIN_HEADING_SPEED_MPS)
            & (sog[:-10] >= MIN_HEADING_SPEED_MPS)
        ).astype(np.int32)
    gate_1s_cnt_10s = pd.Series(gate_1s_ok).rolling(101, min_periods=1).sum().to_numpy()
    cog_win_complete_10s = pd.Series(cog_present.astype(np.int32)).rolling(101, min_periods=1).min().to_numpy() == 1
    alt_win_complete_5s = pd.Series(alt_present.astype(np.int32)).rolling(51, min_periods=1).min().to_numpy() == 1

    m_anc = len(anchor_idx)
    expected: dict[str, np.ndarray] = {c: np.zeros(m_anc, dtype=bool) for c in GATED_FEATURES}
    cog_missing_while_moving = np.zeros(m_anc, dtype=bool)
    is_startup = np.zeros(m_anc, dtype=bool)

    for pos, i in enumerate(anchor_idx):
        ii = int(i)
        if ii < STARTUP_EPOCH_THRESHOLD:
            is_startup[pos] = True
            continue

        # Detect genuine heading-sensor dropout while vehicle IS moving at or above threshold
        if (not np.isnan(sog[ii])) and sog[ii] >= MIN_HEADING_SPEED_MPS and (not cog_present[ii]):
            cog_missing_while_moving[pos] = True

        # Only excuse cog-derived features if raw cog is actually present across the endpoints/window
        c1_exp = bool(
            valid_dt_1s[ii]
            and cog_present[ii]
            and cog_present[ii - 10]
            and sog_present[ii]
            and sog_present[ii - 10]
            and (sog[ii] < MIN_HEADING_SPEED_MPS or sog[ii - 10] < MIN_HEADING_SPEED_MPS)
        )
        c3_exp = bool(
            valid_dt_3s[ii]
            and cog_present[ii]
            and cog_present[ii - 30]
            and sog_present[ii]
            and sog_present[ii - 30]
            and (sog[ii] < MIN_HEADING_SPEED_MPS or sog[ii - 30] < MIN_HEADING_SPEED_MPS)
        )
        cs5_exp = bool(
            cog_present[ii - 49 : ii + 1].all()
            and (not np.isnan(mean_sog_5s[ii]))
            and mean_sog_5s[ii] < MIN_HEADING_SPEED_MPS
        )
        cs10_exp = bool(
            cog_present[ii - 99 : ii + 1].all()
            and (not np.isnan(mean_sog_10s[ii]))
            and mean_sog_10s[ii] < MIN_HEADING_SPEED_MPS
        )
        rg5_exp = bool(
            alt_win_complete_5s[ii]
            and (not np.isnan(path_dist_5s[ii]))
            and path_dist_5s[ii] < 10.0
        )
        t3_exp = bool((not np.isnan(chord_3s[ii])) and chord_3s[ii] < 5.0)
        t10_exp = bool((not np.isnan(chord_10s[ii])) and chord_10s[ii] < 15.0)
        cgr_p90_exp = bool(cog_win_complete_10s[ii] and gate_1s_cnt_10s[ii] < 10)

        expected["cog_rate_1s_deg_s"][pos] = c1_exp
        expected["cog_rate_3s_deg_s"][pos] = c3_exp
        expected["cog_circ_std_5s_deg"][pos] = cs5_exp
        expected["cog_circ_std_10s_deg"][pos] = cs10_exp
        expected["road_grade_5s_pct"][pos] = rg5_exp
        expected["tortuosity_3s"][pos] = t3_exp
        expected["tortuosity_10s"][pos] = t10_exp
        expected["cog_consistency_5s_10s"][pos] = cs5_exp or cs10_exp
        expected["cog_rate_ratio_1s_3s"][pos] = c1_exp or c3_exp
        expected["straightness_10s"][pos] = t10_exp
        expected["cog_rate_p90_10s_deg_s"][pos] = cgr_p90_exp

    return {
        "expected_gated": expected,
        "is_startup": is_startup,
        "cog_missing_while_moving": cog_missing_while_moving,
    }


def apply_display_taxonomy(
    raw_ml_class: str,
    osm_highway: str,
    prob_hw: float | None,
    prob_hi: float,
    missingness_status: str,
    base_reason: str,
) -> tuple[str, str]:
    """
    Transparent OSM-based display post-processing (preserves `raw_ml_class` untouched).
    Never hides invalid/missing-sensor abstentions or ensemble disagreement abstentions.
    """
    if missingness_status in ("unexpected_missing", "startup_incomplete"):
        return UNC, base_reason

    hw = str(osm_highway or "").strip().lower()
    if raw_ml_class == SR:
        if hw in RESIDENTIAL_OSM_TAGS:
            return LOCAL_STREET, f"osm_{hw}_local_street(raw_ml={SR})"
        if hw in OTHER_NON_SERVICE_OSM_TAGS:
            return OTHER_ROAD, f"osm_{hw}_other_road(raw_ml={SR})"
        return SR, base_reason

    # Optional: keep arterial/highway/uncertain decisions strictly intact
    return raw_ml_class, base_reason


def predict_dataframe_step15(
    df: pd.DataFrame,
    bundle: dict[str, Any],
    gate_info: dict[str, Any] | None = None,
    max_missing_fraction: float = MAX_MISSING_FRACTION,
) -> pd.DataFrame:
    """
    Run unmodified frozen Step 12 ensemble inference with:
      - missingness-aware low-speed gating vs unexpected missing-sensor separation
      - transparent residential / non-service display post-processing (`LOCAL_STREET`, `OTHER_ROAD`)
      - full preservation of `raw_ml_class` and original probabilities.
    """
    req_cols: list[str] = bundle["feature_columns"]
    missing_cols = [c for c in req_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Input is missing {len(missing_cols)} required feature column(s) for "
            f"{bundle['name']}: {missing_cols[:10]}"
        )

    X_df = df[req_cols].apply(pd.to_numeric, errors="coerce")
    X = X_df.to_numpy(dtype=np.float64)
    if np.isinf(X).any():
        bad_cols = [req_cols[j] for j in np.where(np.isinf(X).any(axis=0))[0]]
        raise ValueError(f"Infinite values detected in input feature(s): {bad_cols[:10]}")

    n_rows, n_feats = X.shape
    nan_mask = np.isnan(X)
    total_miss_cnt = nan_mask.sum(axis=1)

    if gate_info is not None:
        exp_map: dict[str, np.ndarray] = gate_info["expected_gated"]
        is_startup = np.asarray(gate_info["is_startup"], dtype=bool)
        cog_drop = np.asarray(gate_info["cog_missing_while_moving"], dtype=bool)
    else:
        exp_map = {}
        is_startup = np.zeros(n_rows, dtype=bool)
        cog_drop = np.zeros(n_rows, dtype=bool)

    expected_miss_mask = np.zeros_like(nan_mask, dtype=bool)
    for j, col in enumerate(req_cols):
        if col in exp_map:
            expected_miss_mask[:, j] = nan_mask[:, j] & exp_map[col]

    unexpected_miss_mask = nan_mask & (~expected_miss_mask)
    expected_miss_cnt = expected_miss_mask.sum(axis=1)
    unexpected_miss_cnt = unexpected_miss_mask.sum(axis=1)
    unexpected_miss_frac = unexpected_miss_cnt / max(n_feats, 1)
    total_miss_frac = total_miss_cnt / max(n_feats, 1)

    core_idx = [req_cols.index(c) for c in CORE_REQUIRED_NONNULL if c in req_cols]
    core_missing = nan_mask[:, core_idx].any(axis=1) if core_idx else np.zeros(n_rows, dtype=bool)

    # Strict invalid-input detection:
    #  - core speed missing -> ALWAYS invalid
    #  - startup row (<100) with >20% missing -> startup_incomplete -> UNCERTAIN
    #  - cog sensor dropout while moving >= 1.5 m/s -> unexpected_missing -> UNCERTAIN
    #  - unexpected (non-gated) missing fraction > 20% -> unexpected_missing -> UNCERTAIN
    startup_invalid = is_startup & (total_miss_frac > max_missing_fraction)
    sensor_invalid = core_missing | cog_drop | ((~is_startup) & (unexpected_miss_frac > max_missing_fraction))
    invalid_row = startup_invalid | sensor_invalid

    model_names: list[str] = bundle["model_names"]
    models: dict[str, Any] = bundle["models"]
    policy = bundle["conservative_policy"]
    min_agree = int(policy["min_agreement"])
    prob_hi = float(policy["prob_highway_min"])
    prob_lo = float(policy["prob_service_max"])

    prob_mat = np.column_stack([models[m].predict_proba(X)[:, 1] for m in model_names])
    prob_hw = prob_mat.mean(axis=1)
    prob_sr = 1.0 - prob_hw
    hw_votes = (prob_mat >= 0.5).sum(axis=1)
    agree_cnt = np.maximum(hw_votes, len(model_names) - hw_votes)

    raw_ml_classes: list[str] = []
    display_classes: list[str] = []
    display_rules: list[str] = []
    confs: list[str] = []
    miss_statuses: list[str] = []

    for i in range(n_rows):
        osm_hw = str(df.iloc[i].get("osm_highway", "")) if "osm_highway" in df.columns else ""
        if invalid_row[i]:
            if startup_invalid[i] and not sensor_invalid[i]:
                ms = "startup_incomplete"
                rsn = f"startup_incomplete_window(missing={int(total_miss_cnt[i])}/{n_feats})"
            else:
                ms = "unexpected_missing"
                rsn = (
                    f"unexpected_missing_features(unexp={int(unexpected_miss_cnt[i])}/{n_feats},"
                    f"exp_gated={int(expected_miss_cnt[i])},core_missing={bool(core_missing[i])},"
                    f"cog_moving_dropout={bool(cog_drop[i])})"
                )
            raw_ml_classes.append(UNC)
            display_classes.append(UNC)
            display_rules.append(rsn)
            confs.append("invalid_input")
            miss_statuses.append(ms)
            continue

        # Determine honest missingness status for valid rows
        if is_startup[i] and total_miss_cnt[i] > 0:
            ms = "startup_partial"
        elif unexpected_miss_cnt[i] > 0:
            ms = "partial_unexpected"
        elif expected_miss_cnt[i] > 0:
            ms = "low_speed_gated"
        else:
            ms = "complete"
        miss_statuses.append(ms)

        p_h = float(prob_hw[i])
        ag = int(agree_cnt[i])
        is_art, art_reason = is_urban_arterial_context(df.iloc[i], p_h, prob_hi)
        if is_art:
            raw_c = ART
            base_conf = "medium" if p_h < 0.55 else "low"
            base_rsn = art_reason
        elif int(hw_votes[i]) >= min_agree and p_h >= prob_hi:
            raw_c = HW
            base_conf = "high" if (ag == len(model_names) and p_h >= 0.80) else "medium"
            base_rsn = "conservative_ensemble_highway"
        elif int(len(model_names) - hw_votes[i]) >= min_agree and p_h <= prob_lo:
            raw_c = SR
            base_conf = "high" if (ag == len(model_names) and p_h <= 0.20) else "medium"
            base_rsn = "conservative_ensemble_service_road"
        else:
            raw_c = UNC
            base_conf = "low"
            base_rsn = f"abstain(agree={ag}/{len(model_names)},prob_hw={p_h:.2f})"

        # Cap confidence honestly at "medium" whenever gated/partial NaNs were median-imputed
        if ms in ("low_speed_gated", "startup_partial", "partial_unexpected") and base_conf == "high":
            base_conf = "medium"

        disp_c, disp_rsn = apply_display_taxonomy(raw_c, osm_hw, p_h, prob_hi, ms, base_rsn)
        if ms == "low_speed_gated" and "low_speed_gated" not in disp_rsn:
            disp_rsn = f"{disp_rsn}|low_speed_gated({int(expected_miss_cnt[i])})"

        raw_ml_classes.append(raw_c)
        display_classes.append(disp_c)
        display_rules.append(disp_rsn)
        confs.append(base_conf)

    out_cols: dict[str, Any] = {}
    for id_col in ("queue_id", "matched_osm_id", "corridor_zone_id", "trajectory_id"):
        if id_col in df.columns:
            out_cols[id_col] = df[id_col].values

    out_df = pd.DataFrame(out_cols)
    out_df["model_tier"] = bundle["tier"]
    out_df["model_name"] = bundle["name"]
    out_df["raw_ml_class"] = raw_ml_classes
    out_df["predicted_class"] = display_classes
    out_df["prob_highway"] = np.where(invalid_row, np.nan, np.round(prob_hw, 6))
    out_df["prob_service_road"] = np.where(invalid_row, np.nan, np.round(prob_sr, 6))
    out_df["model_agreement_count"] = np.where(invalid_row, 0, agree_cnt)
    out_df["confidence_level"] = confs
    out_df["missing_feature_count"] = total_miss_cnt.astype(int)
    out_df["expected_gated_missing_count"] = expected_miss_cnt.astype(int)
    out_df["unexpected_missing_count"] = unexpected_miss_cnt.astype(int)
    out_df["missingness_status"] = miss_statuses
    out_df["abstention_reason"] = display_rules
    out_df["label_provenance"] = "final_prototype_inference_step15_display_layer"
    return out_df
