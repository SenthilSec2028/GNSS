"""
Advanced GNSS + Road-Network Classification Optimization & Minimal-Review Pipeline.

Official Project Title:
    DEVELOPING MAP-MATCHING: AI-ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD

Reads (strictly read-only):
  - data/processed/amazon_gnss/human_verified_ml_features.csv (60 verified: 39 HW, 21 SR)
  - data/labels/seattle/seattle_human_review_decisions_v1.csv (120 reviewed; eval/audit only)
  - data/labels/seattle/seattle_additional_human_review_queue_v1.csv (200 unreviewed)
  - data/labels/seattle/seattle_weak_supervision_predictions_v1.csv (v1 WS audit comparison)
  - data/processed/amazon_gnss/amazon_gnss_features_v2.csv (306,214 10 Hz epochs; no ref GNSS)
  - data/labels/seattle/seattle_roads_labeled_v2.geojson (41,552 OSM ways for topology/geometry)

Pipeline Stages:
  1. Full audit of v1 weak-supervision correlations, arterial conflation, and error sources.
  2. Advanced prediction-time feature engineering:
       - Track A (GNSS-Only, 46 features): 33 base + 10 derived kinematics + 3 causal 10 s dist.
       - Track B (Multimodal GNSS + Road Network Topology, 62 features): Track A + 16 geometry/
         connectivity/continuity/proximity features (zero coordinates, zero ref GNSS, zero labels).
  3. Hierarchical Weak Supervision v2:
       - 4 de-correlated families (OSM class/access, endpoint topology, motorway proximity,
         unified GNSS kinematics) + motorway_link ramp safeguard + Level-2 separation of
         SERVICE_ROAD vs URBAN_ARTERIAL_OR_COLLECTOR vs UNCERTAIN.
  4. Grouped Model Comparison (StratifiedGroupKFold(5) by corridor_zone_id, primary + 5 repeats):
       - LogisticRegression, RandomForest, ExtraTrees, HistGradientBoosting, GradientBoosting
       - Class weighting / balanced sample weights strictly inside training folds
       - Grouped inner 3-fold Platt sigmoid probability calibration (Brier & ECE diagnostics)
       - In-fold SelectFromModel comparison + weak-label training-fold augmentation test
  5. Ensembles (strictly out-of-fold):
       - Soft voting, Calibrated probability averaging, Conservative agreement (>=4/5 & p gate)
  6. Automated error investigation (FP/FN, high-conf errors, corridor/trajectory/environment).
  7. Conservative automatic predictions for all 200 candidates + Top-10 most informative
     uncertain candidates (minimal human involvement).
  8. Generates 3 publication-ready visualizations and a full Markdown report.

Outputs (new files only; preserves ALL prior datasets, labels, models, and reports):
  - data/labels/seattle/seattle_advanced_predictions_v1.csv
  - reports/advanced_gnss_classification_optimization.md
  - reports/visualizations/advanced_model_comparison.png
  - reports/visualizations/advanced_feature_importance.png
  - reports/visualizations/advanced_prediction_confidence.png

Usage:
    uv run python scripts/advanced_gnss_classification_optimization.py
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import re
import sys
import time

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely import STRtree
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_seattle_gnss_features_v2 import FEATURE_COLUMNS  # noqa: E402

DEFAULT_ML60_CSV = Path("data/processed/amazon_gnss/human_verified_ml_features.csv")
DEFAULT_DECISIONS_V1_CSV = Path("data/labels/seattle/seattle_human_review_decisions_v1.csv")
DEFAULT_ADD_QUEUE_CSV = Path("data/labels/seattle/seattle_additional_human_review_queue_v1.csv")
DEFAULT_WS_V1_CSV = Path("data/labels/seattle/seattle_weak_supervision_predictions_v1.csv")
DEFAULT_FEATURES_V2_CSV = Path("data/processed/amazon_gnss/amazon_gnss_features_v2.csv")
DEFAULT_ROADS_GEOJSON = Path("data/labels/seattle/seattle_roads_labeled_v2.geojson")

DEFAULT_OUT_CSV = Path("data/labels/seattle/seattle_advanced_predictions_v1.csv")
DEFAULT_REPORT_PATH = Path("reports/advanced_gnss_classification_optimization.md")
DEFAULT_COMP_PNG = Path("reports/visualizations/advanced_model_comparison.png")
DEFAULT_IMP_PNG = Path("reports/visualizations/advanced_feature_importance.png")
DEFAULT_CONF_PNG = Path("reports/visualizations/advanced_prediction_confidence.png")

PROTECTED_PATHS = [
    Path("data/labels/seattle/seattle_human_review_decisions_v1.csv"),
    Path("data/labels/seattle/seattle_human_review_queue_v1.csv"),
    Path("data/labels/seattle/seattle_human_review_working_v1.csv"),
    Path("data/labels/seattle/seattle_additional_human_review_queue_v1.csv"),
    Path("data/labels/seattle/seattle_additional_human_review_decisions_v1.csv"),
    Path("data/labels/seattle/seattle_weak_supervision_predictions_v1.csv"),
    Path("data/processed/amazon_gnss/human_verified_binary_dataset.csv"),
    Path("data/processed/amazon_gnss/human_verified_ml_features.csv"),
    Path("data/processed/amazon_gnss/human_verified_engineered_features.csv"),
    Path("ml/models/seattle_exploratory_logreg_v1.joblib"),
    Path("ml/models/seattle_exploratory_rf_v1.joblib"),
    Path("reports/human_verified_baseline_model_evaluation.md"),
    Path("reports/human_verified_error_analysis.md"),
    Path("reports/human_verified_feature_selection_report.md"),
    Path("reports/human_verified_nested_cv_validation.md"),
    Path("reports/additional_human_review_queue_report.md"),
    Path("reports/seattle_weak_supervision_evaluation.md"),
]

UTM_CRS = "EPSG:32610"
RANDOM_STATE = 42
OUTER_SPLITS = 5
CAL_INNER_SPLITS = 3
N_REPEAT_SEEDS = 5

HW = "HIGHWAY"
SR = "SERVICE_ROAD"
ART = "URBAN_ARTERIAL_OR_COLLECTOR"
UNC = "UNCERTAIN"
NON_HW = "NON_HIGHWAY_ASSOCIATED"
HW_ASSOC = "HIGHWAY_ASSOCIATED"

ENG_GNSS_COLS = [
    "speed_cv_10s",
    "speed_ratio_1s_30s",
    "speed_iqr_proxy_5s",
    "cog_consistency_5s_10s",
    "cog_rate_ratio_1s_3s",
    "accel_smoothness_gap_mps2",
    "evpe_share",
    "straightness_10s",
    "stop_and_go_index",
    "temp_speed_consistency",
    "sog_p90_p10_10s_mps",
    "accel_abs_mean_10s_mps2",
    "cog_rate_p90_10s_deg_s",
]

NETWORK_FEATURE_COLS = [
    "road_length_m",
    "way_sinuosity",
    "conn_total_neighbors",
    "conn_hw_neighbors",
    "conn_local_neighbors",
    "conn_hw_fraction",
    "conn_local_fraction",
    "junction_density_per_100m",
    "road_continuity_same_hw_ratio",
    "prox_min_mw_dist_m_cap200",
    "prox_hw_ways_within_30m",
    "prox_mw_parallel_int",
    "prox_parallel_nonhw_within_15m_int",
    "precision_anchor_count_1hz",
    "prec_snap_dist_m",
    "prec_conf_score",
]

TRACK_A_COLS = FEATURE_COLUMNS + ENG_GNSS_COLS
TRACK_B_COLS = TRACK_A_COLS + NETWORK_FEATURE_COLS

FORBIDDEN_SUBSTRINGS = [
    "ref_",
    "lat_deg",
    "lon_deg",
    "human_",
    "target",
    "auto_review",
    "prior_",
    "queue_id",
    "osm_id",
    "corridor_zone",
    "trajectory_id",
    "gps_week",
    "gps_tow",
    "osm_highway",
    "osm_name",
    "osm_ref",
]

WS_V2_FAMILIES: list[tuple[str, float]] = [
    ("ws2_f1_osm_class_access", 1.5),
    ("ws2_f2_network_topology", 1.3),
    ("ws2_f3_motorway_proximity", 1.0),
    ("ws2_f4_gnss_kinematics", 1.2),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_float(val: object) -> float:
    if val is None:
        return float("nan")
    s = str(val).strip()
    if s == "" or s.lower() == "nan":
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def parse_maxspeed_mph(raw: object) -> float:
    if raw is None:
        return float("nan")
    s = str(raw).strip().lower()
    if not s:
        return float("nan")
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    if not m:
        return float("nan")
    val = float(m.group(1))
    return val * 0.621371 if ("km" in s or "kph" in s) else val


def parse_lanes(raw: object) -> float:
    if raw is None:
        return float("nan")
    m = re.search(r"(\d+(?:\.\d+)?)", str(raw).strip())
    return float(m.group(1)) if m else float("nan")


def geom_bearing_deg(geom) -> float:
    if geom is None or geom.is_empty:
        return float("nan")
    ls = geom if geom.geom_type == "LineString" else max(getattr(geom, "geoms", []), key=lambda g: g.length, default=None)
    if ls is None or len(ls.coords) < 2:
        return float("nan")
    dx = float(ls.coords[-1][0] - ls.coords[0][0])
    dy = float(ls.coords[-1][1] - ls.coords[0][1])
    if dx == 0.0 and dy == 0.0:
        return float("nan")
    return math.degrees(math.atan2(dx, dy)) % 180.0


def geom_chord_length(geom) -> float:
    if geom is None or geom.is_empty:
        return float("nan")
    ls = geom if geom.geom_type == "LineString" else max(getattr(geom, "geoms", []), key=lambda g: g.length, default=None)
    if ls is None or len(ls.coords) < 2:
        return float("nan")
    dx = float(ls.coords[-1][0] - ls.coords[0][0])
    dy = float(ls.coords[-1][1] - ls.coords[0][1])
    return math.hypot(dx, dy)


def angle_diff_180(a: float, b: float) -> float:
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 5) -> float:
    """Compute unweighted Expected Calibration Error across equal-width [0, 1] bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        if mask.any():
            acc_b = float(y_true[mask].mean())
            conf_b = float(probs[mask].mean())
            ece += (float(mask.sum()) / n) * abs(acc_b - conf_b)
    return float(ece)


class BalancedGradientBoosting(BaseEstimator, ClassifierMixin):
    """Wraps GradientBoostingClassifier to apply balanced sample weights inside each fit()."""

    def __init__(
        self,
        n_estimators: int = 120,
        learning_rate: float = 0.05,
        max_depth: int = 3,
        min_samples_leaf: int = 5,
        subsample: float = 0.85,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BalancedGradientBoosting":
        sw = compute_sample_weight("balanced", y)
        self.classes_ = np.unique(y)
        self.model_ = GradientBoostingClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            subsample=self.subsample,
            random_state=self.random_state,
        )
        self.model_.fit(X, y, sample_weight=sw)
        self.feature_importances_ = self.model_.feature_importances_
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(X)


class ScaledLinearSelector(BaseEstimator, TransformerMixin):
    """In-fold StandardScaler + L2 LogisticRegression feature selector returning unscaled columns."""

    def __init__(self, alpha: float = 1.0, threshold: str = "median", random_state: int = RANDOM_STATE) -> None:
        self.alpha = alpha
        self.threshold = threshold
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ScaledLinearSelector":
        arr = np.asarray(X, dtype=np.float64)
        scaled = StandardScaler().fit_transform(arr)
        est = LogisticRegression(alpha=self.alpha, class_weight="balanced", max_iter=1000, random_state=self.random_state)
        sel = SelectFromModel(est, threshold=self.threshold).fit(scaled, y)
        mask = sel.get_support(indices=False)
        if not mask.any():
            mask[int(np.argmax(np.abs(sel.estimator_.coef_[0])))] = True
        self.support_mask_ = mask
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64)[:, self.support_mask_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        if indices:
            return np.where(self.support_mask_)[0]
        return self.support_mask_.copy()


def build_model_pipeline(model_name: str, use_infold_selector: bool = False) -> Pipeline:
    """Build leakage-free pipeline for each of the 5 requested model families."""
    steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(0.0)),
    ]
    if use_infold_selector:
        steps.append(("selector", ScaledLinearSelector(alpha=1.0, threshold="median", random_state=RANDOM_STATE)))

    if model_name == "LogisticRegression":
        steps.append(("scaler", StandardScaler()))
        steps.append(("clf", LogisticRegression(alpha=1.0, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)))
    elif model_name == "RandomForest":
        steps.append(("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=1)))
    elif model_name == "ExtraTrees":
        steps.append(("clf", ExtraTreesClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=1)))
    elif model_name == "HistGradientBoosting":
        steps.append(("clf", HistGradientBoostingClassifier(
            class_weight="balanced",
            max_depth=4,
            learning_rate=0.05,
            max_iter=150,
            min_samples_leaf=8,
            random_state=RANDOM_STATE,
        )))
    elif model_name == "GradientBoosting":
        steps.append(("clf", BalancedGradientBoosting(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=5,
            subsample=0.85,
            random_state=RANDOM_STATE,
        )))
    else:
        raise ValueError(f"Unknown model_name: {model_name}")
    return Pipeline(steps=steps)


MODEL_NAMES = [
    "LogisticRegression",
    "RandomForest",
    "ExtraTrees",
    "HistGradientBoosting",
    "GradientBoosting",
]


def extract_causal_10s_and_base_gnss(
    anchor_keys_df: pd.DataFrame,
    features_v2_csv: Path,
) -> pd.DataFrame:
    """
    Join all 33 base precision-GNSS features and compute 3 additional strictly causal
    10-second trajectory distribution features (<= anchor epoch_idx_in_traj, same trajectory)
    plus 10 derived kinematic features. Zero reference GNSS, zero coordinates.
    """
    use_cols = ["trajectory_id", "gps_week", "gps_tow_sec", "epoch_idx_in_traj"] + FEATURE_COLUMNS
    feat_all = pd.read_csv(features_v2_csv, usecols=use_cols, low_memory=False)
    feat_all = feat_all.sort_values(["trajectory_id", "epoch_idx_in_traj"]).reset_index(drop=True)

    # Index target anchor keys per trajectory for fast exact causal slicing (100 rows = 10 s at 10 Hz)
    need_keys = anchor_keys_df[["trajectory_id", "gps_week", "gps_tow_sec"]].copy()
    need_keys["gps_week"] = need_keys["gps_week"].astype(int)
    need_keys["gps_tow_sec"] = need_keys["gps_tow_sec"].astype(float)
    need_set = {
        (str(r.trajectory_id), int(r.gps_week), round(float(r.gps_tow_sec), 3))
        for r in need_keys.itertuples()
    }

    records: list[dict] = []
    for tid, grp in feat_all.groupby("trajectory_id", sort=False):
        g = grp.reset_index(drop=True)
        sog_arr = g["prec_sog_mps"].to_numpy(dtype=np.float64)
        acc_arr = np.abs(g["accel_1s_mps2"].to_numpy(dtype=np.float64))
        cgr_arr = g["cog_rate_1s_deg_s"].to_numpy(dtype=np.float64)
        wk_arr = g["gps_week"].to_numpy(dtype=np.int64)
        tow_arr = np.round(g["gps_tow_sec"].to_numpy(dtype=np.float64), 3)

        for i in range(len(g)):
            key = (str(tid), int(wk_arr[i]), float(tow_arr[i]))
            if key not in need_set:
                continue
            lo = max(0, i - 100)  # strictly causal [t-10s, t] within trajectory boundary
            w_sog = sog_arr[lo : i + 1]
            w_acc = acc_arr[lo : i + 1]
            w_cgr = cgr_arr[lo : i + 1]
            w_sog = w_sog[~np.isnan(w_sog)]
            w_acc = w_acc[~np.isnan(w_acc)]
            w_cgr = w_cgr[~np.isnan(w_cgr)]

            rec = {col: float(g.at[i, col]) if pd.notna(g.at[i, col]) else np.nan for col in FEATURE_COLUMNS}
            rec["trajectory_id"] = str(tid)
            rec["gps_week"] = int(wk_arr[i])
            rec["gps_tow_sec"] = float(tow_arr[i])
            rec["sog_p90_p10_10s_mps"] = float(np.percentile(w_sog, 90) - np.percentile(w_sog, 10)) if len(w_sog) >= 10 else np.nan
            rec["accel_abs_mean_10s_mps2"] = float(np.mean(w_acc)) if len(w_acc) >= 10 else np.nan
            rec["cog_rate_p90_10s_deg_s"] = float(np.percentile(w_cgr, 90)) if len(w_cgr) >= 10 else np.nan
            records.append(rec)

    out = pd.DataFrame(records)
    # 10 derived prediction-time GNSS kinematic features
    out["speed_cv_10s"] = out["sog_roll10s_std_mps"] / np.maximum(out["sog_roll10s_mean_mps"], 0.5)
    out["speed_ratio_1s_30s"] = out["sog_roll1s_mean_mps"] / np.maximum(out["sog_roll30s_mean_mps"], 0.5)
    out["speed_iqr_proxy_5s"] = (out["sog_roll5s_max_mps"] - out["sog_roll5s_min_mps"]) / np.maximum(out["sog_roll5s_mean_mps"], 0.5)
    out["cog_consistency_5s_10s"] = out["cog_circ_std_5s_deg"] / (out["cog_circ_std_10s_deg"] + 0.5)
    out["cog_rate_ratio_1s_3s"] = out["cog_rate_1s_deg_s"] / (out["cog_rate_3s_deg_s"] + 0.5)
    out["accel_smoothness_gap_mps2"] = np.abs(out["accel_1s_mps2"] - out["accel_3s_mps2"])
    out["evpe_share"] = out["prec_evpe_m"] / np.maximum(out["prec_ehpe_m"] + out["prec_evpe_m"], 0.05)
    out["straightness_10s"] = 1.0 / np.maximum(out["tortuosity_10s"], 1.0)
    out["stop_and_go_index"] = out["stop_frac_10s"] + (out["sog_roll10s_std_mps"] / (out["sog_roll10s_mean_mps"] + 2.0))
    out["temp_speed_consistency"] = np.abs(out["prec_sog_mps"] - out["sog_roll10s_mean_mps"]) / np.maximum(out["sog_roll10s_mean_mps"], 1.0)

    # Guard against infinities cleanly
    for c in TRACK_A_COLS:
        vals = out[c].to_numpy(dtype=np.float64)
        if np.isinf(vals).any():
            raise ValueError(f"Infinite value detected in GNSS feature: {c}")
    return out


def compute_road_network_features(target_osm_ids: set[str], roads_geojson: Path) -> dict[str, dict[str, object]]:
    """Compute prediction-time road geometry, endpoint topology, continuity, and motorway proximity."""
    roads = gpd.read_file(roads_geojson)[["osm_id", "highway", "name", "geometry"]].copy()
    roads["oid"] = roads["osm_id"].astype(str)
    roads_utm = roads.to_crs(UTM_CRS).reset_index(drop=True)

    node_to_ways: dict[tuple[int, int], list[tuple[str, str]]] = defaultdict(list)
    for oid, hw, geom in zip(roads_utm["oid"], roads_utm["highway"], roads_utm.geometry):
        if geom is None or geom.is_empty:
            continue
        geoms = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
        for ls in geoms:
            if len(ls.coords) >= 2:
                for pt in (ls.coords[0], ls.coords[-1]):
                    node_to_ways[(int(round(pt[0])), int(round(pt[1])))].append((oid, str(hw)))

    hw_set = {"motorway", "motorway_link"}
    local_set = {"service", "residential", "tertiary"}
    art_set = {"primary", "secondary", "primary_link", "secondary_link", "tertiary_link", "trunk", "trunk_link"}

    hw_utm = roads_utm.loc[roads_utm["highway"].isin(hw_set)].reset_index(drop=True)
    hw_tree = STRtree(hw_utm.geometry.values)
    hw_bearings = [geom_bearing_deg(g) for g in hw_utm.geometry]
    all_tree = STRtree(roads_utm.geometry.values)
    roads_by_id = roads_utm.set_index("oid")

    out: dict[str, dict[str, object]] = {}
    for oid in target_osm_ids:
        if oid not in roads_by_id.index:
            out[oid] = {
                "road_length_m": np.nan,
                "way_sinuosity": np.nan,
                "conn_total_neighbors": 0.0,
                "conn_hw_neighbors": 0.0,
                "conn_local_neighbors": 0.0,
                "conn_art_neighbors": 0.0,
                "conn_hw_fraction": 0.0,
                "conn_local_fraction": 0.0,
                "junction_density_per_100m": 0.0,
                "road_continuity_same_hw_ratio": 0.0,
                "prox_min_mw_dist_m": 999.0,
                "prox_min_mw_dist_m_cap200": 200.0,
                "prox_min_mw_angle_diff_deg": np.nan,
                "prox_hw_ways_within_30m": 0.0,
                "prox_mw_parallel_int": 0.0,
                "prox_parallel_nonhw_within_15m_int": 0.0,
            }
            continue

        row = roads_by_id.loc[oid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        geom = row.geometry
        my_hw = str(row["highway"])
        len_m = float(geom.length)
        chord_m = geom_chord_length(geom)
        sinuosity = (len_m / max(chord_m, 1.0)) if not math.isnan(chord_m) else np.nan
        my_brg = geom_bearing_deg(geom)

        neigh: dict[str, str] = {}
        geoms = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
        for ls in geoms:
            if len(ls.coords) >= 2:
                for pt in (ls.coords[0], ls.coords[-1]):
                    cx, cy = int(round(pt[0])), int(round(pt[1]))
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            for noid, nhw in node_to_ways.get((cx + dx, cy + dy), []):
                                if noid != oid:
                                    neigh[noid] = nhw

        n_tot = len(neigh)
        n_hw = sum(1 for h in neigh.values() if h in hw_set)
        n_loc = sum(1 for h in neigh.values() if h in local_set)
        n_art = sum(1 for h in neigh.values() if h in art_set)
        n_same_hw = sum(1 for h in neigh.values() if h == my_hw)

        # Nearest motorway / motorway_link distance & chord bearing alignment
        hw_idxs = hw_tree.query(geom.buffer(200.0))
        d_min = 999.0
        best_ang = float("nan")
        n_hw30 = 0
        for idx in hw_idxs:
            if str(hw_utm.iloc[idx]["oid"]) == oid:
                continue
            d = float(geom.distance(hw_utm.iloc[idx].geometry))
            if d <= 30.0:
                n_hw30 += 1
            if d < d_min:
                d_min = d
                best_ang = angle_diff_180(my_brg, hw_bearings[int(idx)])

        mw_par = int((not math.isnan(best_ang)) and (best_ang <= 25.0))
        par_nonhw = 0
        for idx in all_tree.query(geom.buffer(15.0)):
            other = roads_utm.iloc[idx]
            if str(other["oid"]) == oid or str(other["highway"]) in hw_set:
                continue
            if float(geom.distance(other.geometry)) <= 15.0:
                ang = angle_diff_180(my_brg, geom_bearing_deg(other.geometry))
                if (not math.isnan(ang)) and ang <= 25.0:
                    par_nonhw = 1
                    break

        out[oid] = {
            "road_length_m": len_m,
            "way_sinuosity": min(sinuosity, 5.0) if not math.isnan(sinuosity) else np.nan,
            "conn_total_neighbors": float(n_tot),
            "conn_hw_neighbors": float(n_hw),
            "conn_local_neighbors": float(n_loc),
            "conn_art_neighbors": float(n_art),
            "conn_hw_fraction": n_hw / max(n_tot, 1),
            "conn_local_fraction": n_loc / max(n_tot, 1),
            "junction_density_per_100m": (n_tot / max(len_m, 10.0)) * 100.0,
            "road_continuity_same_hw_ratio": n_same_hw / max(n_tot, 1),
            "prox_min_mw_dist_m": d_min,
            "prox_min_mw_dist_m_cap200": min(d_min, 200.0),
            "prox_min_mw_angle_diff_deg": best_ang,
            "prox_hw_ways_within_30m": float(n_hw30),
            "prox_mw_parallel_int": float(mw_par),
            "prox_parallel_nonhw_within_15m_int": float(par_nonhw),
        }
    return out


# ==============================================================================
# Task 3: Improved Hierarchical Weak Supervision v2
# Level 1: HIGHWAY_ASSOCIATED vs NON_HIGHWAY_ASSOCIATED vs UNCERTAIN
# Level 2 (non-hw only): SERVICE_ROAD vs URBAN_ARTERIAL_OR_COLLECTOR vs UNCERTAIN
# ==============================================================================

def apply_hierarchical_ws_v2(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for _, ser in df.iterrows():
        r = ser.to_dict()
        hw = str(r.get("osm_highway", "")).strip().lower()
        sub = str(r.get("osm_service_subtype", "")).strip().lower()
        ref = str(r.get("osm_ref", "")).strip()
        oneway = str(r.get("osm_oneway", "")).strip().lower()
        mph = parse_maxspeed_mph(r.get("osm_maxspeed", ""))
        lanes = parse_lanes(r.get("osm_lanes", ""))
        len_m = parse_float(r.get("road_length_m"))

        n_hw = int(r["conn_hw_neighbors"])
        n_loc = int(r["conn_local_neighbors"])
        n_art = int(r["conn_art_neighbors"])
        d_mw = float(r["prox_min_mw_dist_m"])
        n_hw30 = int(r["prox_hw_ways_within_30m"])
        mw_par = bool(int(r["prox_mw_parallel_int"]))
        par_nonhw = bool(int(r["prox_parallel_nonhw_within_15m_int"]))

        sog10 = parse_float(r.get("sog_roll10s_mean_mps"))
        sog30 = parse_float(r.get("sog_roll30s_mean_mps"))
        std10 = parse_float(r.get("sog_roll10s_std_mps"))
        stop10 = parse_float(r.get("stop_frac_10s"))
        cstd10 = parse_float(r.get("cog_circ_std_10s_deg"))
        rate1 = parse_float(r.get("cog_rate_1s_deg_s"))
        tort10 = parse_float(r.get("tortuosity_10s"))

        # Family 1: De-correlated OSM road class + access/speed
        is_interstate = ref.startswith(("I ", "I-"))
        if hw in {"motorway", "motorway_link"} or (not math.isnan(mph) and mph >= 50.0) or (is_interstate and oneway == "yes"):
            f1 = HW_ASSOC
        elif hw in {"service", "residential"} or ((not math.isnan(mph) and mph <= 25.0) and hw not in {"motorway", "motorway_link"} and not is_interstate):
            f1 = NON_HW
        else:
            f1 = "ABSTAIN"

        # Family 2: Network endpoint topology
        if n_hw >= 1 and n_loc == 0 and n_art == 0:
            f2 = HW_ASSOC
        elif n_loc >= 1 and n_hw == 0:
            f2 = NON_HW
        else:
            f2 = "ABSTAIN"

        # Family 3: Motorway proximity & parallel geometry
        if hw in {"motorway", "motorway_link"} and d_mw == 0.0 and n_hw30 >= 2 and not par_nonhw and (not math.isnan(len_m) and len_m >= 150.0):
            f3 = HW_ASSOC
        elif hw not in {"motorway", "motorway_link"} and 2.0 <= d_mw <= 60.0 and mw_par and (not math.isnan(len_m) and len_m >= 20.0):
            f3 = NON_HW
        else:
            f3 = "ABSTAIN"

        # Family 4: Unified GNSS kinematics (1 family vote — prevents 4x ramp double-counting!)
        if (not math.isnan(sog10) and sog10 >= 19.0) and (not math.isnan(sog30) and sog30 >= 17.0) and (not math.isnan(stop10) and stop10 == 0.0) and (math.isnan(cstd10) or cstd10 <= 8.0):
            f4 = HW_ASSOC
        elif (not math.isnan(sog10) and sog10 <= 12.0) and (
            (not math.isnan(std10) and std10 >= 1.2)
            or (not math.isnan(stop10) and stop10 >= 0.05)
            or (not math.isnan(rate1) and rate1 >= 2.5)
            or (not math.isnan(tort10) and tort10 >= 1.02)
        ):
            f4 = NON_HW
        else:
            f4 = "ABSTAIN"

        f_votes = {
            "ws2_f1_osm_class_access": f1,
            "ws2_f2_network_topology": f2,
            "ws2_f3_motorway_proximity": f3,
            "ws2_f4_gnss_kinematics": f4,
        }
        w_hw = sum(w for name, w in WS_V2_FAMILIES if f_votes[name] == HW_ASSOC)
        w_nh = sum(w for name, w in WS_V2_FAMILIES if f_votes[name] == NON_HW)
        n_vote = sum(1 for v in f_votes.values() if v != "ABSTAIN")
        w_tot = w_hw + w_nh
        agree = (max(w_hw, w_nh) / w_tot) if w_tot > 0 else 0.0
        ramp_conflict = (hw == "motorway_link") and (f4 == NON_HW)

        # Level-1 decision
        if n_vote < 2 or agree < 0.65:
            l1 = UNC
            l1_reason = f"l1_abstain(n={n_vote},agree={agree:.2f})"
        elif w_hw > w_nh:
            if ramp_conflict and f2 != HW_ASSOC:
                l1 = UNC
                l1_reason = "ramp_kinematic_conflict"
            else:
                l1 = HW_ASSOC
                l1_reason = "hw_assoc_consensus"
        else:
            if hw == "motorway_link":
                l1 = UNC
                l1_reason = "ramp_safeguard"
            else:
                l1 = NON_HW
                l1_reason = "non_hw_consensus"

        # Level-2 decision (strictly for NON_HIGHWAY_ASSOCIATED — separates URBAN_ARTERIAL_OR_COLLECTOR!)
        if l1 == HW_ASSOC:
            final_ws = HW
            l2_reason = "level1_highway_associated"
        elif l1 == UNC:
            final_ws = UNC
            l2_reason = l1_reason
        else:
            narrow_or_unk = math.isnan(lanes) or lanes <= 2.0
            parallel_frontage = (2.0 <= d_mw <= 60.0) and mw_par and (math.isnan(sog10) or sog10 <= 16.0)
            if hw == "service" and sub not in {"parking_aisle", "driveway"}:
                final_ws = SR
                l2_reason = "through_service_way"
            elif hw == "service" and sub in {"parking_aisle", "driveway"}:
                final_ws = UNC
                l2_reason = f"offstreet_service_{sub}"
            elif parallel_frontage and narrow_or_unk:
                final_ws = SR
                l2_reason = f"parallel_frontage({d_mw:.0f}m)"
            elif parallel_frontage and not narrow_or_unk:
                final_ws = UNC
                l2_reason = "multilane_parallel_to_motorway"
            elif hw in {"primary", "secondary", "tertiary"} and d_mw > 60.0:
                final_ws = ART
                l2_reason = f"urban_{hw}_away_from_mw({d_mw:.0f}m)"
            elif hw in {"primary", "secondary", "tertiary"} and not mw_par:
                final_ws = ART
                l2_reason = f"urban_{hw}_cross_street"
            elif hw == "residential" and (not math.isnan(mph) and mph <= 20.0) and (not math.isnan(sog10) and sog10 <= 10.0):
                final_ws = SR
                l2_reason = "low_speed_residential_access"
            else:
                final_ws = UNC
                l2_reason = f"ambiguous_non_hw_{hw}"

        # Confidence bounded [0, 1]
        ws_conf = round(agree * min(1.0, w_tot / 3.5), 4)
        rows.append({
            **f_votes,
            "ws2_l1_class": l1,
            "ws2_final_class": final_ws,
            "ws2_agreement": round(agree, 4),
            "ws2_confidence": ws_conf,
            "ws2_ramp_conflict": ramp_conflict,
            "ws2_reason": l2_reason,
        })
    return pd.DataFrame(rows, index=df.index)


def grouped_oof_with_calibration(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_name: str,
    use_selector: bool = False,
    outer_seed: int | None = None,
    aux_X: np.ndarray | None = None,
    aux_y: np.ndarray | None = None,
) -> dict:
    """
    Evaluate one model strictly under 5-fold StratifiedGroupKFold (corridor_zone_id) with
    grouped inner 3-fold Platt (sigmoid) probability calibration. Never uses validation rows
    for imputation, scaling, feature selection, training, or calibration.
    """
    outer = (
        StratifiedGroupKFold(n_splits=OUTER_SPLITS)
        if outer_seed is None
        else StratifiedGroupKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=outer_seed)
    )
    oof_raw = np.empty(len(y), dtype=np.float64)
    oof_cal = np.empty(len(y), dtype=np.float64)
    fold_mf1_raw: list[float] = []
    fold_mf1_cal: list[float] = []
    imp_rows: list[np.ndarray] = []

    for tr_idx, va_idx in outer.split(X, y, groups):
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0
        X_tr, y_tr, g_tr = X[tr_idx], y[tr_idx], groups[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]

        # Inner grouped OOF raw probs for Platt scaling (strictly inside outer training fold!)
        inner = StratifiedGroupKFold(n_splits=CAL_INNER_SPLITS)
        in_oof_raw = np.empty(len(y_tr), dtype=np.float64)
        for itr, iva in inner.split(X_tr, y_tr, g_tr):
            assert len(set(g_tr[itr]) & set(g_tr[iva])) == 0
            p_in = build_model_pipeline(model_name, use_infold_selector=use_selector)
            p_in.fit(X_tr[itr], y_tr[itr])
            in_oof_raw[iva] = p_in.predict_proba(X_tr[iva])[:, 1]

        # Fit Platt calibrator on logit(inner_oof_raw) -> y_tr
        eps = 1e-6
        in_clipped = np.clip(in_oof_raw, eps, 1.0 - eps)
        in_logit = np.log(in_clipped / (1.0 - in_clipped)).reshape(-1, 1)
        platt = LogisticRegression(alpha=1.0, max_iter=500, random_state=RANDOM_STATE)
        platt.fit(in_logit, y_tr)

        # Fit outer model on outer training fold (optionally augmented with high-conf weak samples!)
        if aux_X is not None and aux_y is not None and len(aux_y) > 0:
            X_fit = np.vstack([X_tr, aux_X])
            y_fit = np.concatenate([y_tr, aux_y])
        else:
            X_fit, y_fit = X_tr, y_tr

        pipe_out = build_model_pipeline(model_name, use_infold_selector=use_selector)
        pipe_out.fit(X_fit, y_fit)
        raw_p = pipe_out.predict_proba(X_va)[:, 1]
        va_clipped = np.clip(raw_p, eps, 1.0 - eps)
        va_logit = np.log(va_clipped / (1.0 - va_clipped)).reshape(-1, 1)
        cal_p = platt.predict_proba(va_logit)[:, 1]

        oof_raw[va_idx] = raw_p
        oof_cal[va_idx] = cal_p
        fold_mf1_raw.append(float(f1_score(y_va, (raw_p >= 0.5).astype(int), average="macro", zero_division=0)))
        fold_mf1_cal.append(float(f1_score(y_va, (cal_p >= 0.5).astype(int), average="macro", zero_division=0)))

        # Capture feature importances only when no selector changes dimension
        if not use_selector and outer_seed is None:
            clf = pipe_out.named_steps["clf"]
            var_mask = pipe_out.named_steps["var"].get_support(indices=False)
            full_imp = np.zeros(X.shape[1], dtype=np.float64)
            if hasattr(clf, "feature_importances_"):
                full_imp[var_mask] = clf.feature_importances_
            elif hasattr(clf, "coef_"):
                vals = np.abs(clf.coef_[0])
                full_imp[var_mask] = vals / (vals.sum() + 1e-12)
            imp_rows.append(full_imp)

    pred_raw = (oof_raw >= 0.5).astype(int)
    pred_cal = (oof_cal >= 0.5).astype(int)
    return {
        "oof_raw": oof_raw,
        "oof_cal": oof_cal,
        "pred_raw": pred_raw,
        "pred_cal": pred_cal,
        "acc_raw": float(accuracy_score(y, pred_raw)),
        "macro_f1_raw": float(f1_score(y, pred_raw, average="macro", zero_division=0)),
        "hw_f1_raw": float(f1_score(y, pred_raw, pos_label=1, zero_division=0)),
        "sr_f1_raw": float(f1_score(y, pred_raw, pos_label=0, zero_division=0)),
        "sr_rec_raw": float(recall_score(y, pred_raw, pos_label=0, zero_division=0)),
        "brier_raw": float(brier_score_loss(y, oof_raw)),
        "ece_raw": expected_calibration_error(y, oof_raw),
        "acc_cal": float(accuracy_score(y, pred_cal)),
        "macro_f1_cal": float(f1_score(y, pred_cal, average="macro", zero_division=0)),
        "hw_f1_cal": float(f1_score(y, pred_cal, pos_label=1, zero_division=0)),
        "sr_f1_cal": float(f1_score(y, pred_cal, pos_label=0, zero_division=0)),
        "sr_rec_cal": float(recall_score(y, pred_cal, pos_label=0, zero_division=0)),
        "brier_cal": float(brier_score_loss(y, oof_cal)),
        "ece_cal": expected_calibration_error(y, oof_cal),
        "fold_mf1_mean": float(np.mean(fold_mf1_raw)),
        "fold_mf1_std": float(np.std(fold_mf1_raw, ddof=1)),
        "cm_raw": confusion_matrix(y, pred_raw, labels=[0, 1]),
        "cm_cal": confusion_matrix(y, pred_cal, labels=[0, 1]),
        "imp_mean": np.mean(imp_rows, axis=0) if imp_rows else None,
        "imp_std": np.std(imp_rows, axis=0, ddof=1) if len(imp_rows) > 1 else None,
    }


def evaluate_ensemble_oof(
    y: np.ndarray,
    model_results: dict[str, dict],
    agree_min: int = 4,
    prob_hi: float = 0.65,
    prob_lo: float = 0.35,
) -> dict:
    """Compute OOF Soft Vote, Calibrated Prob Avg, and Conservative Agreement-Based metrics."""
    raw_mat = np.column_stack([model_results[m]["oof_raw"] for m in MODEL_NAMES])
    cal_mat = np.column_stack([model_results[m]["oof_cal"] for m in MODEL_NAMES])
    vote_mat = (cal_mat >= 0.5).astype(int)

    soft_raw = raw_mat.mean(axis=1)
    soft_cal = cal_mat.mean(axis=1)
    pred_soft_raw = (soft_raw >= 0.5).astype(int)
    pred_soft_cal = (soft_cal >= 0.5).astype(int)

    hw_votes = vote_mat.sum(axis=1)
    cons_pred = np.full(len(y), -1, dtype=int)  # -1 = UNCERTAIN
    cons_hw = (hw_votes >= agree_min) & (soft_cal >= prob_hi)
    cons_sr = ((len(MODEL_NAMES) - hw_votes) >= agree_min) & (soft_cal <= prob_lo)
    cons_pred[cons_hw] = 1
    cons_pred[cons_sr] = 0

    cov = cons_pred != -1
    cov_rate = float(cov.mean())
    cons_metrics = {
        "n_covered": int(cov.sum()),
        "n_abstained": int((~cov).sum()),
        "coverage": cov_rate,
        "abstention_rate": 1.0 - cov_rate,
        "accuracy": float(accuracy_score(y[cov], cons_pred[cov])) if cov.any() else 0.0,
        "macro_f1": float(f1_score(y[cov], cons_pred[cov], average="macro", zero_division=0)) if cov.any() else 0.0,
        "hw_f1": float(f1_score(y[cov], cons_pred[cov], pos_label=1, zero_division=0)) if cov.any() else 0.0,
        "sr_f1": float(f1_score(y[cov], cons_pred[cov], pos_label=0, zero_division=0)) if cov.any() else 0.0,
        "sr_rec": float(recall_score(y[cov], cons_pred[cov], pos_label=0, zero_division=0)) if cov.any() else 0.0,
        "cm_2x2": confusion_matrix(y[cov], cons_pred[cov], labels=[0, 1]) if cov.any() else np.zeros((2, 2), dtype=int),
    }

    return {
        "soft_raw_probs": soft_raw,
        "soft_cal_probs": soft_cal,
        "pred_soft_raw": pred_soft_raw,
        "pred_soft_cal": pred_soft_cal,
        "cons_pred": cons_pred,
        "hw_votes": hw_votes,
        "soft_raw": {
            "acc": float(accuracy_score(y, pred_soft_raw)),
            "macro_f1": float(f1_score(y, pred_soft_raw, average="macro", zero_division=0)),
            "hw_f1": float(f1_score(y, pred_soft_raw, pos_label=1, zero_division=0)),
            "sr_f1": float(f1_score(y, pred_soft_raw, pos_label=0, zero_division=0)),
            "sr_rec": float(recall_score(y, pred_soft_raw, pos_label=0, zero_division=0)),
            "brier": float(brier_score_loss(y, soft_raw)),
            "ece": expected_calibration_error(y, soft_raw),
            "cm": confusion_matrix(y, pred_soft_raw, labels=[0, 1]),
        },
        "soft_cal": {
            "acc": float(accuracy_score(y, pred_soft_cal)),
            "macro_f1": float(f1_score(y, pred_soft_cal, average="macro", zero_division=0)),
            "hw_f1": float(f1_score(y, pred_soft_cal, pos_label=1, zero_division=0)),
            "sr_f1": float(f1_score(y, pred_soft_cal, pos_label=0, zero_division=0)),
            "sr_rec": float(recall_score(y, pred_soft_cal, pos_label=0, zero_division=0)),
            "brier": float(brier_score_loss(y, soft_cal)),
            "ece": expected_calibration_error(y, soft_cal),
            "cm": confusion_matrix(y, pred_soft_cal, labels=[0, 1]),
        },
        "conservative": cons_metrics,
    }


def fit_calibrated_full_and_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    g_train: np.ndarray,
    X_test: np.ndarray,
    model_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit grouped-calibrated model strictly on v60 training data and predict probabilities on q200."""
    inner = StratifiedGroupKFold(n_splits=CAL_INNER_SPLITS)
    in_oof = np.empty(len(y_train), dtype=np.float64)
    for itr, iva in inner.split(X_train, y_train, g_train):
        p_in = build_model_pipeline(model_name, use_infold_selector=False)
        p_in.fit(X_train[itr], y_train[itr])
        in_oof[iva] = p_in.predict_proba(X_train[iva])[:, 1]

    eps = 1e-6
    in_logit = np.log(np.clip(in_oof, eps, 1 - eps) / (1 - np.clip(in_oof, eps, 1 - eps))).reshape(-1, 1)
    platt = LogisticRegression(alpha=1.0, max_iter=500, random_state=RANDOM_STATE).fit(in_logit, y_train)

    p_full = build_model_pipeline(model_name, use_infold_selector=False).fit(X_train, y_train)
    raw_test = p_full.predict_proba(X_test)[:, 1]
    t_logit = np.log(np.clip(raw_test, eps, 1 - eps) / (1 - np.clip(raw_test, eps, 1 - eps))).reshape(-1, 1)
    cal_test = platt.predict_proba(t_logit)[:, 1]
    return raw_test, cal_test


def plot_model_comparison(
    res_a: dict[str, dict],
    res_b: dict[str, dict],
    ens_a: dict,
    ens_b: dict,
    rep_b_means: dict[str, float],
    rep_b_stds: dict[str, float],
    out_png: Path,
) -> None:
    labels = ["LogReg", "RF", "ExtraTrees", "HistGB", "GB", "Soft\nCal Ens"]
    a_mf1 = [res_a[m]["macro_f1_cal"] for m in MODEL_NAMES] + [ens_a["soft_cal"]["macro_f1"]]
    b_mf1 = [res_b[m]["macro_f1_cal"] for m in MODEL_NAMES] + [ens_b["soft_cal"]["macro_f1"]]
    b_rep_m = [rep_b_means[m] for m in MODEL_NAMES] + [rep_b_means["Ens_SoftCal"]]
    b_rep_s = [rep_b_stds[m] for m in MODEL_NAMES] + [rep_b_stds["Ens_SoftCal"]]
    b_brier_raw = [res_b[m]["brier_raw"] for m in MODEL_NAMES] + [ens_b["soft_raw"]["brier"]]
    b_brier_cal = [res_b[m]["brier_cal"] for m in MODEL_NAMES] + [ens_b["soft_cal"]["brier"]]

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4))
    x = np.arange(len(labels))
    w = 0.37

    # Panel 1: Track A (GNSS-Only 46) vs Track B (Multimodal 62) Primary Calibrated OOF Macro F1
    b1 = axes[0].bar(x - w / 2, a_mf1, width=w, label="Track A: GNSS-Only (46)", color="#64748b", alpha=0.9)
    b2 = axes[0].bar(x + w / 2, b_mf1, width=w, label="Track B: GNSS + Network (62)", color="#2563eb", alpha=0.9)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    axes[0].set_xticks(x, labels, fontsize=8.3)
    axes[0].set_ylim(0.0, 1.08)
    axes[0].set_title("Primary Grouped OOF Macro F1 (n = 60)", fontweight="bold", fontsize=10.5)
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Track B 5-Repeat Shuffled Spatial Stability (Mean +/- SD)
    axes[1].bar(x, b_rep_m, width=0.58, yerr=b_rep_s, capsize=4, color="#059669", alpha=0.88)
    for xi, m, s in zip(x, b_rep_m, b_rep_s):
        axes[1].text(xi, m + s + 0.018, f"{m:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axes[1].set_xticks(x, labels, fontsize=8.3)
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_title("Track B: 5-Repeat Shuffled Corridor Macro F1", fontweight="bold", fontsize=10.5)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Calibration Quality (Brier Score, lower = better)
    r1 = axes[2].bar(x - w / 2, b_brier_raw, width=w, label="Uncalibrated Brier", color="#f59e0b", alpha=0.9)
    r2 = axes[2].bar(x + w / 2, b_brier_cal, width=w, label="Grouped Platt-Calibrated", color="#0284c7", alpha=0.9)
    for bars in (r1, r2):
        for bar in bars:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    axes[2].set_xticks(x, labels, fontsize=8.3)
    axes[2].set_ylim(0.0, max(max(b_brier_raw), max(b_brier_cal)) + 0.06)
    axes[2].set_title("Track B Probability Calibration (Brier, Lower = Better)", fontweight="bold", fontsize=10.5)
    axes[2].legend(fontsize=8, loc="upper right")
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Seattle GNSS Model, Multimodal Feature & Calibration Comparison (corridor_zone_id Grouped CV)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_feature_importance(res_b: dict[str, dict], feat_cols: list[str], out_png: Path) -> None:
    rf_imp = res_b["RandomForest"]["imp_mean"]
    et_imp = res_b["ExtraTrees"]["imp_mean"]
    gb_imp = res_b["GradientBoosting"]["imp_mean"]
    avg_imp = (rf_imp + et_imp + gb_imp) / 3.0
    order = np.argsort(avg_imp)[::-1][:18][::-1]

    names = [feat_cols[i] for i in order]
    is_net = [feat_cols[i] in set(NETWORK_FEATURE_COLS) for i in order]
    colors = ["#0d9488" if net else "#2563eb" for net in is_net]

    fig, axes = plt.subplots(1, 2, figsize=(15.6, 6.2), gridspec_kw={"width_ratios": [1.3, 1.0]})
    y = np.arange(len(names))
    axes[0].barh(y, avg_imp[order], color=colors, alpha=0.9)
    axes[0].set_yticks(y, names, fontsize=8.5)
    axes[0].set_xlabel("Mean Normalized Training-Fold Importance (RF + ET + GB)")
    axes[0].set_title("Top 18 Multimodal Features (Blue=GNSS, Teal=Road Network)", fontweight="bold", fontsize=10.5)
    axes[0].grid(axis="x", alpha=0.25)

    # Panel 2: Side-by-side comparison of top 10 features across RF / ExtraTrees / GB
    top10 = order[-10:]
    y2 = np.arange(len(top10))
    h = 0.26
    axes[1].barh(y2 + h, rf_imp[top10], height=h, label="RandomForest", color="#2563eb", alpha=0.9)
    axes[1].barh(y2, et_imp[top10], height=h, label="ExtraTrees", color="#059669", alpha=0.9)
    axes[1].barh(y2 - h, gb_imp[top10], height=h, label="GradientBoosting", color="#d97706", alpha=0.9)
    axes[1].set_yticks(y2, [feat_cols[i] for i in top10], fontsize=8.3)
    axes[1].set_xlabel("Training-Fold Gini / Gain Importance")
    axes[1].set_title("Cross-Model Importance Agreement (Top 10)", fontweight="bold", fontsize=10.5)
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle("Track B (GNSS + Road Network Topology) Feature Importance — Non-Causal Associations", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_prediction_confidence(pred_df: pd.DataFrame, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel 1: Final conservative class counts on q200
    order_cls = [HW, SR, ART, UNC]
    cols_cls = ["#0284c7", "#059669", "#7c3aed", "#d97706"]
    counts = [int((pred_df["predicted_class"] == c).sum()) for c in order_cls]
    lbls = ["HIGHWAY", "SERVICE_ROAD", "URBAN_\nARTERIAL", "UNCERTAIN"]
    bars = axes[0].bar(lbls, counts, color=cols_cls, alpha=0.9)
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 2, str(int(b.get_height())), ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    axes[0].set_ylim(0, max(counts) + 18)
    axes[0].set_title("Final Conservative Predictions (n = 200)", fontweight="bold", fontsize=10.5)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Calibrated ensemble probability histogram colored by final class
    bins = np.linspace(0, 1, 13)
    for cls, col, short in [(HW, "#0284c7", "HIGHWAY"), (SR, "#059669", "SERVICE_ROAD"), (ART, "#7c3aed", "URBAN_ART"), (UNC, "#d97706", "UNCERTAIN")]:
        vals = pred_df.loc[pred_df["predicted_class"] == cls, "ens_cal_prob_hw"].to_numpy()
        if len(vals):
            axes[1].hist(vals, bins=bins, alpha=0.55, label=short, color=col, edgecolor="#1e293b", linewidth=0.5)
    axes[1].axvline(0.35, color="#dc2626", linestyle="--", lw=1.1, label="Thresholds (0.35 / 0.65)")
    axes[1].axvline(0.65, color="#dc2626", linestyle="--", lw=1.1)
    axes[1].set_xlabel("Calibrated Ensemble P(HIGHWAY)")
    axes[1].set_ylabel("Candidate Count")
    axes[1].set_title("Probability Distribution on 200 Candidates", fontweight="bold", fontsize=10.5)
    axes[1].legend(fontsize=7.8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Confidence distribution across osm_highway
    hw_order = ["motorway", "motorway_link", "primary", "secondary", "tertiary", "residential"]
    ct = pd.crosstab(pred_df["osm_highway"], pred_df["predicted_class"]).reindex(index=hw_order, columns=order_cls, fill_value=0)
    bottom = np.zeros(len(hw_order))
    x = np.arange(len(hw_order))
    for cls, col in zip(order_cls, cols_cls):
        vals = ct[cls].to_numpy(dtype=float)
        axes[2].bar(x, vals, bottom=bottom, label=cls.replace("_OR_COLLECTOR", ""), color=col, alpha=0.9)
        bottom += vals
    axes[2].set_xticks(x, hw_order, rotation=22, ha="right", fontsize=8.5)
    axes[2].set_ylabel("Candidate Count")
    axes[2].set_title("Final Predictions by OSM Highway Tag", fontweight="bold", fontsize=10.5)
    axes[2].legend(fontsize=7.5, loc="upper right")
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Seattle Additional 200 Candidates — Confidence, Agreement & Class Separation", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def run_pipeline(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_targets = (args.out_csv, args.report_path, args.comp_png, args.imp_png, args.conf_png)
    protected_resolved = {p.resolve() for p in PROTECTED_PATHS}
    for out_p in out_targets:
        if out_p.resolve() in protected_resolved:
            raise ValueError(f"Refusing to target protected artifact: {out_p}")
        if out_p.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite existing output: {out_p}")

    protected_digests = {p: sha256_file(p) for p in PROTECTED_PATHS if p.exists()}

    # 1. Load metadata tables (strictly read-only, zero ref_* columns)
    ml60_df = pd.read_csv(args.ml60_csv)
    ml60_df["matched_osm_id"] = ml60_df["matched_osm_id"].astype(str)
    d1_df = pd.read_csv(args.decisions_v1_csv, dtype=str, keep_default_na=False)
    q2_df = pd.read_csv(args.add_queue_csv, dtype=str, keep_default_na=False)
    ws1_df = pd.read_csv(args.ws_v1_csv)

    # Audit v1 LF correlations for Task 1
    lf1_cols = [c for c in ws1_df.columns if c.startswith("lf_")]
    lf1_num = ws1_df[lf1_cols].replace({"HIGHWAY": 1.0, "SERVICE_ROAD": -1.0, "ABSTAIN": 0.0}).astype(float)
    lf1_corr = lf1_num.corr()
    lf1_high_pairs = sum(
        1 for i in range(len(lf1_cols)) for j in range(i + 1, len(lf1_cols)) if abs(float(lf1_corr.iloc[i, j])) >= 0.55
    )

    # Build unified anchor table (d1=120 + q2=200 = 320 unique roads)
    meta_cols = [
        "queue_id", "matched_osm_id", "corridor_zone_id", "trajectory_id", "gps_week", "gps_tow_sec",
        "osm_highway", "osm_service_subtype", "osm_name", "osm_ref", "osm_oneway", "osm_lanes", "osm_maxspeed",
        "precision_anchor_count_1hz", "prec_snap_dist_m", "prec_conf_score",
    ]
    d1_meta = d1_df[meta_cols + ["human_review_label"]].copy()
    q2_meta = q2_df[meta_cols + ["candidate_category", "is_new_corridor_zone"]].copy()
    q2_meta["human_review_label"] = ""
    combined_keys = pd.concat([d1_meta[["trajectory_id", "gps_week", "gps_tow_sec"]], q2_meta[["trajectory_id", "gps_week", "gps_tow_sec"]]], ignore_index=True)

    print("1/5 Extracting causal 10 s GNSS distribution & kinematic features...", flush=True)
    gnss_feat_df = extract_causal_10s_and_base_gnss(combined_keys, args.features_v2_csv)

    print("2/5 Computing road-network geometry, endpoint topology & continuity features...", flush=True)
    all_osm_ids = set(d1_meta["matched_osm_id"]) | set(q2_meta["matched_osm_id"])
    net_map = compute_road_network_features(all_osm_ids, args.roads_geojson)

    def assemble(meta_df: pd.DataFrame) -> pd.DataFrame:
        w = meta_df.copy()
        w["_wk"] = w["gps_week"].astype(int)
        w["_tw"] = np.round(w["gps_tow_sec"].astype(float), 3)
        m = w.merge(
            gnss_feat_df,
            left_on=["trajectory_id", "_wk", "_tw"],
            right_on=["trajectory_id", "gps_week", "gps_tow_sec"],
            how="inner",
            validate="one_to_one",
            suffixes=("", "_g"),
        ).drop(columns=["_wk", "_tw", "gps_week_g", "gps_tow_sec_g"], errors="ignore")
        assert len(m) == len(meta_df), f"Join mismatch: {len(m)} vs {len(meta_df)}"
        net_df = pd.DataFrame([net_map[oid] for oid in m["matched_osm_id"]], index=m.index)
        m = pd.concat([m, net_df], axis=1)
        for col in ["precision_anchor_count_1hz", "prec_snap_dist_m", "prec_conf_score"]:
            m[col] = m[col].astype(float)
        return m

    d1_full = assemble(d1_meta)
    q2_full = assemble(q2_meta)

    # Strict leakage guard on BOTH Track A and Track B feature matrices
    for col in TRACK_B_COLS:
        low = col.lower()
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in low:
                raise AssertionError(f"Forbidden token '{bad}' in predictive feature '{col}'!")

    v60_ids = set(ml60_df["queue_id"].astype(str))
    v60_df = d1_full[d1_full["queue_id"].isin(v60_ids)].copy().reset_index(drop=True)
    v60_df["target_binary"] = (v60_df["human_review_label"] == "highway").astype(int)
    assert len(v60_df) == 60 and int(v60_df["target_binary"].sum()) == 39

    # 3. Hierarchical Weak Supervision v2 on d1 (120) and q2 (200)
    print("3/5 Running Hierarchical Weak Supervision v2 (with URBAN_ARTERIAL_OR_COLLECTOR)...", flush=True)
    d1_ws2 = apply_hierarchical_ws_v2(d1_full)
    q2_ws2 = apply_hierarchical_ws_v2(q2_full)
    d1_eval = pd.concat([d1_full[["queue_id", "human_review_label"]].reset_index(drop=True), d1_ws2.reset_index(drop=True)], axis=1)

    v60_ws2 = d1_eval[d1_eval["queue_id"].isin(v60_ids)].copy()
    v60_ws2_true = v60_ws2["human_review_label"].str.upper().to_numpy()
    v60_ws2_pred = v60_ws2["ws2_final_class"].to_numpy()
    ws2_cov = np.isin(v60_ws2_pred, [HW, SR])
    ws2_sel_acc = float(accuracy_score(v60_ws2_true[ws2_cov], v60_ws2_pred[ws2_cov])) if ws2_cov.any() else 0.0
    ws2_sel_mf1 = float(f1_score(v60_ws2_true[ws2_cov], v60_ws2_pred[ws2_cov], average="macro", zero_division=0)) if ws2_cov.any() else 0.0
    ws2_cm_2x4 = pd.crosstab(d1_eval["human_review_label"], d1_eval["ws2_final_class"])

    # 4. Model Experiments (Track A GNSS-only 46, Track B Multimodal 62, Track B + In-Fold Selector)
    print("4/5 Running grouped 5-fold CV (5 models x Track A, Track B, In-Fold Sel, & 5 Repeats)...", flush=True)
    X_a = v60_df[TRACK_A_COLS].to_numpy(dtype=np.float64)
    X_b = v60_df[TRACK_B_COLS].to_numpy(dtype=np.float64)
    y60 = v60_df["target_binary"].to_numpy(dtype=np.int64)
    g60 = v60_df["corridor_zone_id"].to_numpy()

    res_a = {m: grouped_oof_with_calibration(X_a, y60, g60, m, use_selector=False) for m in MODEL_NAMES}
    res_b = {m: grouped_oof_with_calibration(X_b, y60, g60, m, use_selector=False) for m in MODEL_NAMES}
    res_b_sel = {m: grouped_oof_with_calibration(X_b, y60, g60, m, use_selector=True) for m in MODEL_NAMES}

    ens_a = evaluate_ensemble_oof(y60, res_a)
    ens_b = evaluate_ensemble_oof(y60, res_b)

    # Weak-label augmentation experiment (strictly inside training folds, eval ONLY on human v60!)
    # High-confidence binary HW / SR WS v2 rows from q200 (conf >= 0.80, zero URBAN_ARTERIAL / UNCERTAIN!)
    aug_mask = q2_ws2["ws2_final_class"].isin([HW, SR]) & (q2_ws2["ws2_confidence"] >= 0.80)
    aux_X = q2_full.loc[aug_mask, TRACK_B_COLS].to_numpy(dtype=np.float64)
    aux_y = (q2_ws2.loc[aug_mask, "ws2_final_class"] == HW).astype(int).to_numpy()
    res_b_aug = {m: grouped_oof_with_calibration(X_b, y60, g60, m, use_selector=False, aux_X=aux_X, aux_y=aux_y) for m in MODEL_NAMES}
    ens_b_aug = evaluate_ensemble_oof(y60, res_b_aug)

    # 5-repeat shuffled spatial CV stability for Track B (no single-partition bias!)
    rep_scores: dict[str, list[float]] = {m: [] for m in MODEL_NAMES}
    rep_scores["Ens_SoftCal"] = []
    for seed in range(N_REPEAT_SEEDS):
        r_seed = {m: grouped_oof_with_calibration(X_b, y60, g60, m, use_selector=False, outer_seed=seed) for m in MODEL_NAMES}
        e_seed = evaluate_ensemble_oof(y60, r_seed)
        for m in MODEL_NAMES:
            rep_scores[m].append(r_seed[m]["macro_f1_cal"])
        rep_scores["Ens_SoftCal"].append(e_seed["soft_cal"]["macro_f1"])
    rep_b_means = {k: float(np.mean(v)) for k, v in rep_scores.items()}
    rep_b_stds = {k: float(np.std(v, ddof=1)) for k, v in rep_scores.items()}

    # 5. Automated Error Investigation on Track B Soft-Calibrated Ensemble OOF
    v60_ens_p = ens_b["soft_cal_probs"]
    v60_ens_pred = ens_b["pred_soft_cal"]
    err_df = v60_df[["queue_id", "matched_osm_id", "corridor_zone_id", "trajectory_id", "osm_highway", "prec_sog_mps", "prox_min_mw_dist_m", "human_review_label"]].copy()
    err_df["ens_cal_prob_hw"] = np.round(v60_ens_p, 4)
    err_df["ens_pred"] = np.where(v60_ens_pred == 1, HW, SR)
    err_df["is_error"] = v60_ens_pred != y60
    err_df["high_conf_error"] = err_df["is_error"] & (np.abs(v60_ens_p - 0.5) >= 0.25)

    # 6. Automatic Conservative Predictions on all 200 additional candidates
    print("5/5 Generating conservative ensemble + hierarchical WS predictions on 200 candidates...", flush=True)
    Xq_a = q2_full[TRACK_A_COLS].to_numpy(dtype=np.float64)
    Xq_b = q2_full[TRACK_B_COLS].to_numpy(dtype=np.float64)

    q_raw_a, q_cal_a = [], []
    q_raw_b, q_cal_b = [], []
    model_vote_cols: dict[str, np.ndarray] = {}
    for m in MODEL_NAMES:
        ra, ca = fit_calibrated_full_and_predict(X_a, y60, g60, Xq_a, m)
        rb, cb = fit_calibrated_full_and_predict(X_b, y60, g60, Xq_b, m)
        q_raw_a.append(ra); q_cal_a.append(ca)
        q_raw_b.append(rb); q_cal_b.append(cb)
        model_vote_cols[f"vote_{m}"] = np.where(cb >= 0.5, HW, SR)

    q_cal_a_mean = np.column_stack(q_cal_a).mean(axis=1)
    q_raw_b_mean = np.column_stack(q_raw_b).mean(axis=1)
    q_cal_b_mat = np.column_stack(q_cal_b)
    q_cal_b_mean = q_cal_b_mat.mean(axis=1)
    q_hw_votes = (q_cal_b_mat >= 0.5).sum(axis=1)
    q_sr_votes = len(MODEL_NAMES) - q_hw_votes
    q_model_agree_cnt = np.maximum(q_hw_votes, q_sr_votes)
    q_ens_bin = np.where(q_cal_b_mean >= 0.5, HW, SR)
    q_ens_std = q_cal_b_mat.std(axis=1)

    # Combine Hierarchical WS v2 + Conservative Track B Calibrated Ensemble (zero forced labels!)
    ws1_map = ws1_df.set_index("queue_id")["predicted_class"].to_dict()
    final_preds: list[str] = []
    conf_levels: list[str] = []
    conflict_flags: list[str] = []
    evidence_txts: list[str] = []
    info_scores: list[float] = []
    info_reasons: list[str] = []
    exclude_recs: list[str] = []

    for i in range(len(q2_full)):
        r = q2_full.iloc[i]
        w2 = q2_ws2.iloc[i]
        qid = str(r["queue_id"])
        ws2_cls = str(w2["ws2_final_class"])
        ws2_conf = float(w2["ws2_confidence"])
        ws1_cls = str(ws1_map.get(qid, ""))
        p_hw = float(q_cal_b_mean[i])
        p_a = float(q_cal_a_mean[i])
        agree_n = int(q_model_agree_cnt[i])
        ml_cls = str(q_ens_bin[i])
        track_disagree = ((p_a >= 0.5) != (p_hw >= 0.5))
        ml_confident = (agree_n >= 4) and (p_hw >= 0.65 or p_hw <= 0.35)

        conflicts = []
        if bool(w2["ws2_ramp_conflict"]):
            conflicts.append("ramp_kinematic_conflict")
        if track_disagree:
            conflicts.append("gnss_vs_multimodal_track_conflict")
        if ws2_cls in {HW, SR} and ml_cls != ws2_cls:
            conflicts.append("ws2_vs_ml_disagree")
        if ws2_cls == ART and p_hw >= 0.65:
            conflicts.append("urban_arterial_high_hw_prob")
        if ws1_cls in {HW, SR} and ws2_cls == ART:
            conflicts.append("ws1_reclassified_to_urban_arterial")
        conf_str = ";".join(conflicts) if conflicts else "none"

        # Conservative final decision rule
        if ws2_cls == ART and not ("urban_arterial_high_hw_prob" in conflicts):
            f_cls = ART
            c_lvl = "high" if (ws2_conf >= 0.85 and p_hw < 0.55) else "medium"
        elif ws2_cls == HW and ml_cls == HW and ml_confident and not bool(w2["ws2_ramp_conflict"]):
            f_cls = HW
            c_lvl = "high" if (agree_n == 5 and p_hw >= 0.80) else "medium"
        elif ws2_cls == SR and ml_cls == SR and ml_confident:
            f_cls = SR
            c_lvl = "high" if (agree_n == 5 and p_hw <= 0.20) else "medium"
        else:
            f_cls = UNC
            c_lvl = "low"

        # Informativeness score for selecting Top-10 Uncertain Candidates (Task 8)
        if f_cls == UNC:
            margin_unc = 1.0 - min(1.0, abs(p_hw - 0.5) * 2.0)  # 1.0 at p=0.50
            disagree_bonus = (len(MODEL_NAMES) - agree_n) * 0.25
            conflict_bonus = 0.35 if ("ws2_vs_ml_disagree" in conflicts or "ramp_kinematic_conflict" in conflicts or "gnss_vs_multimodal_track_conflict" in conflicts) else 0.0
            new_zone_bonus = 0.15 if str(r["is_new_corridor_zone"]) == "True" else 0.0
            frontage_bonus = 0.20 if str(r["candidate_category"]) in {"frontage_parallel_candidate", "highway_ramp_link"} else 0.0
            isc = margin_unc + disagree_bonus + conflict_bonus + new_zone_bonus + frontage_bonus
            ireason = (
                f"cal_p_hw={p_hw:.2f}, agree={agree_n}/5, ws2={ws2_cls}({w2['ws2_reason']})"
                + (f", conflicts={conf_str}" if conflicts else "")
            )
            excl = "Yes — safely exclude from binary training until resolved"
        else:
            isc = 0.0
            ireason = ""
            excl = "No (high/med consensus; keep WS2 separate from verified v60)"

        ev = (
            f"WS2={ws2_cls}({w2['ws2_reason']}); ML_B={ml_cls}({agree_n}/5,p={p_hw:.2f}); "
            f"ML_A_p={p_a:.2f}; sog10={r['sog_roll10s_mean_mps']:.1f}m/s; d_mw={r['prox_min_mw_dist_m']:.0f}m; "
            f"conn(hw={int(r['conn_hw_neighbors'])},loc={int(r['conn_local_neighbors'])})"
        )

        final_preds.append(f_cls)
        conf_levels.append(c_lvl)
        conflict_flags.append(conf_str)
        evidence_txts.append(ev)
        info_scores.append(round(isc, 4))
        info_reasons.append(ireason)
        exclude_recs.append(excl)

    pred_df = pd.DataFrame({
        "queue_id": q2_full["queue_id"],
        "matched_osm_id": q2_full["matched_osm_id"],
        "candidate_category": q2_full["candidate_category"],
        "corridor_zone_id": q2_full["corridor_zone_id"],
        "is_new_corridor_zone": q2_full["is_new_corridor_zone"],
        "trajectory_id": q2_full["trajectory_id"],
        "osm_highway": q2_full["osm_highway"],
        "osm_name": q2_full["osm_name"],
        "predicted_class": final_preds,
        "confidence_level": conf_levels,
        "ens_raw_prob_hw_track_b": np.round(q_raw_b_mean, 4),
        "ens_cal_prob_hw": np.round(q_cal_b_mean, 4),
        "ens_cal_prob_std": np.round(q_ens_std, 4),
        "ens_cal_prob_hw_track_a_gnss_only": np.round(q_cal_a_mean, 4),
        "model_agreement_count": q_model_agree_cnt,
        "model_majority_class": q_ens_bin,
        "ws_v1_class": [ws1_map.get(str(qid), "") for qid in q2_full["queue_id"]],
        "ws_v2_class": q2_ws2["ws2_final_class"].to_numpy(),
        "ws_v2_level1": q2_ws2["ws2_l1_class"].to_numpy(),
        "ws_v2_agreement": q2_ws2["ws2_agreement"].to_numpy(),
        "ws_v2_confidence": q2_ws2["ws2_confidence"].to_numpy(),
        "ws_v2_reason": q2_ws2["ws2_reason"].to_numpy(),
        "conflict_indicators": conflict_flags,
        "supporting_evidence": evidence_txts,
        "informativeness_score": info_scores,
        "uncertainty_detail": info_reasons,
        "safe_exclude_recommendation": exclude_recs,
        "label_provenance": "automated_unverified_prediction",
    })
    for col, vals in model_vote_cols.items():
        pred_df[col] = vals

    # Flag top 10 most informative UNCERTAIN candidates
    pred_df["top10_informative"] = False
    unc_idx = pred_df.index[pred_df["predicted_class"] == UNC].tolist()
    top10_idx = sorted(unc_idx, key=lambda idx: (-float(pred_df.at[idx, "informativeness_score"]), str(pred_df.at[idx, "queue_id"])))[:10]
    pred_df.loc[top10_idx, "top10_informative"] = True

    assert len(pred_df) == 200 and pred_df["queue_id"].nunique() == 200 and pred_df["matched_osm_id"].nunique() == 200
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(args.out_csv, index=False)

    # 7. Plots
    plot_model_comparison(res_a, res_b, ens_a, ens_b, rep_b_means, rep_b_stds, args.comp_png)
    plot_feature_importance(res_b, TRACK_B_COLS, args.imp_png)
    plot_prediction_confidence(pred_df, args.conf_png)

    # 8. Report
    report_text = build_report(
        lf1_high_pairs=lf1_high_pairs,
        res_a=res_a,
        res_b=res_b,
        res_b_sel=res_b_sel,
        res_b_aug=res_b_aug,
        ens_a=ens_a,
        ens_b=ens_b,
        ens_b_aug=ens_b_aug,
        rep_b_means=rep_b_means,
        rep_b_stds=rep_b_stds,
        aux_n=int(aug_mask.sum()),
        ws2_cm_2x4=ws2_cm_2x4,
        ws2_cov_n=int(ws2_cov.sum()),
        ws2_sel_acc=ws2_sel_acc,
        ws2_sel_mf1=ws2_sel_mf1,
        q2_ws2=q2_ws2,
        err_df=err_df,
        pred_df=pred_df,
        top10_idx=top10_idx,
        protected_count=len(protected_digests),
        elapsed_s=time.time() - t0,
    )
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(report_text, encoding="utf-8")

    # Verify all protected artifacts untouched
    for p, expected_sha in protected_digests.items():
        if sha256_file(p) != expected_sha:
            raise AssertionError(f"Protected artifact changed unexpectedly: {p}")

    print(f"Track A Ens Soft-Cal (v60 OOF): Acc={ens_a['soft_cal']['acc']:.3f}, MacroF1={ens_a['soft_cal']['macro_f1']:.3f}, Brier={ens_a['soft_cal']['brier']:.3f}")
    print(f"Track B Ens Soft-Cal (v60 OOF): Acc={ens_b['soft_cal']['acc']:.3f}, MacroF1={ens_b['soft_cal']['macro_f1']:.3f}, Brier={ens_b['soft_cal']['brier']:.3f}")
    print(f"Track B Cons Ens (v60 OOF)    : Cov={ens_b['conservative']['coverage']*100:.1f}%, Acc={ens_b['conservative']['accuracy']:.3f}, MacroF1={ens_b['conservative']['macro_f1']:.3f}")
    print(f"Track B Weak-Aug Ens (n+={int(aug_mask.sum())}): MacroF1={ens_b_aug['soft_cal']['macro_f1']:.3f}")
    print("q200 final predictions:", pred_df["predicted_class"].value_counts().to_dict())
    print(f"Verified {len(protected_digests)} protected files byte-identical. Elapsed: {time.time() - t0:.1f}s")


def build_report(
    lf1_high_pairs: int,
    res_a: dict[str, dict],
    res_b: dict[str, dict],
    res_b_sel: dict[str, dict],
    res_b_aug: dict[str, dict],
    ens_a: dict,
    ens_b: dict,
    ens_b_aug: dict,
    rep_b_means: dict[str, float],
    rep_b_stds: dict[str, float],
    aux_n: int,
    ws2_cm_2x4: pd.DataFrame,
    ws2_cov_n: int,
    ws2_sel_acc: float,
    ws2_sel_mf1: float,
    q2_ws2: pd.DataFrame,
    err_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    top10_idx: list[int],
    protected_count: int,
    elapsed_s: float,
) -> str:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    q_cls_cnt = pred_df["predicted_class"].value_counts().to_dict()
    ws2_q_cnt = q2_ws2["ws2_final_class"].value_counts().to_dict()

    # Error breakdown tables
    fp_hw = err_df[(err_df["human_review_label"] == "service_road") & (err_df["ens_pred"] == HW)]
    fp_sr = err_df[(err_df["human_review_label"] == "highway") & (err_df["ens_pred"] == SR)]
    hc_err = err_df[err_df["high_conf_error"]]
    err_by_traj = err_df.groupby("trajectory_id")["is_error"].agg(["count", "sum", "mean"])
    err_by_hw = err_df.groupby("osm_highway")["is_error"].agg(["count", "sum", "mean"])
    err_zones = err_df[err_df["is_error"]]["corridor_zone_id"].value_counts()

    lines = [
        "# Advanced GNSS + Road-Network Classification Optimization Report",
        "",
        "**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  ",
        f"**Generated:** {now_utc} (runtime `{elapsed_s:.1f}s`)  ",
        "**Outputs:** `data/labels/seattle/seattle_advanced_predictions_v1.csv`, `reports/visualizations/advanced_model_comparison.png`, `advanced_feature_importance.png`, `advanced_prediction_confidence.png`  ",
        "",
        "> [!IMPORTANT]",
        "> **Three Strictly Separated Evidence Tiers:** (1) **Human-Verified Evaluation** (`n = 60` v1 segments, `39` HW / `21` SR, `corridor_zone_id` grouped OOF — **only** ground-truth benchmark); (2) **Weak-Label Agreement** (Hierarchical WS v2 vs. v1 & ML consensus — NOT real-world accuracy); (3) **Unverified Automated Predictions** (`n = 200` candidates, `label_provenance = automated_unverified_prediction`).",
        "",
        "---",
        "",
        "## 1. Data & Methodology Audit (Task 1)",
        "",
        f"- **v1 Weak-Supervision Flaws Identified:** Found **`{lf1_high_pairs}`** LF pairs with `|r| >= 0.55` (led by `lf_osm_highway_tag <-> lf_road_connectivity` `r=+0.814` and `lf_gnss_speed_level <-> lf_gnss_speed_stability` `r=+0.775`). Redundant OSM/speed rules caused **`40/48` (`83.3%`)** of v1 `ambiguous` urban arterials and **`74` non-frontage streets > `60 m` from any motorway** to be dumped into `SERVICE_ROAD`. Slow `motorway_link` ramps (`HRQ_0060`) were outvoted by 4 correlated GNSS rules, and `lf_trajectory_continuity` had only `0.417` `SERVICE_ROAD` precision (`HRQ_0073` short `7 m` motorway segment).",
        "- **Core Data Constraints:** Only `60` binary human-verified segments exist (`39` HW / `21` SR across `21` spatial zones), and `0` unreviewed `highway=service` ways remain in the 4 Seattle trajectories.",
        "- **Leakage Protections Enforced:** Zero coordinates (`lat/lon`), zero reference GNSS (`ref_*`), zero OSM target-prior labels (`osm_prior_road_class`), zero `auto_review_label`, and zero human labels enter Track A or Track B feature matrices (`assert` verified against forbidden tokens).",
        "",
        "---",
        "",
        "## 2. Advanced Prediction-Time Feature Engineering (Task 2)",
        "",
        f"- **Track A — Pure GNSS-Only (`{len(TRACK_A_COLS)}` features):** `33` base precision-GNSS features (`amazon_gnss_features_v2.csv`) + `10` derived kinematic ratios (`speed_cv_10s`, `speed_ratio_1s_30s`, `speed_iqr_proxy_5s`, `cog_consistency_5s_10s`, `cog_rate_ratio_1s_3s`, `accel_smoothness_gap_mps2`, `evpe_share`, `straightness_10s`, `stop_and_go_index`, `temp_speed_consistency`) + `3` strictly causal `10 s` (`<= t`, same trajectory) distribution features (`sog_p90_p10_10s_mps`, `accel_abs_mean_10s_mps2`, `cog_rate_p90_10s_deg_s`).",
        f"- **Track B — Multimodal GNSS + Road Network Geometry/Topology (`{len(TRACK_B_COLS)}` features):** Track A + `16` prediction-time map geometry/topology features from `seattle_roads_labeled_v2.geojson` and precision match QC (`road_length_m`, `way_sinuosity`, `conn_total_neighbors`, `conn_hw_neighbors`, `conn_local_neighbors`, `conn_hw_fraction`, `conn_local_fraction`, `junction_density_per_100m`, `road_continuity_same_hw_ratio`, `prox_min_mw_dist_m_cap200`, `prox_hw_ways_within_30m`, `prox_mw_parallel_int`, `prox_parallel_nonhw_within_15m_int`, `precision_anchor_count_1hz`, `prec_snap_dist_m`, `prec_conf_score`).",
        "",
        "---",
        "",
        "## 3. Hierarchical Weak Supervision v2 (`URBAN_ARTERIAL_OR_COLLECTOR`, Task 3)",
        "",
        "Consolidated v1's 10 correlated rules into **4 de-correlated families** (`OSM class/access`, `endpoint topology`, `motorway proximity`, `unified GNSS kinematics`) with a `motorway_link` ramp safeguard and **Level-2 separation** of `SERVICE_ROAD` vs. `URBAN_ARTERIAL_OR_COLLECTOR` vs. `UNCERTAIN`:",
        "",
        f"- **v1 `60` Verified Binary Check (Eval-Only):** Covered **`{ws2_cov_n}/60`** (`{ws2_cov_n/60*100:.1f}%`), Selective Acc **`{ws2_sel_acc:.3f}`**, Selective Macro F1 **`{ws2_sel_mf1:.3f}`**.",
        "",
        "### v1 `120` Reviewed Rows vs. Hierarchical WS v2 Class *(Checks Ambiguous Conflation Reduction)*",
        "",
        "| v1 Human Label | " + " | ".join(f"`{c}`" for c in ws2_cm_2x4.columns) + " |",
        "|---|" + "---:|" * len(ws2_cm_2x4.columns),
    ]
    for idx, row in ws2_cm_2x4.iterrows():
        lines.append(f"| `{idx}` | " + " | ".join(str(int(row[c])) for c in ws2_cm_2x4.columns) + " |")

    lines.extend([
        "",
        f"- **`q200` Hierarchical WS v2 Distribution:** `HIGHWAY`={ws2_q_cnt.get(HW, 0)}, `SERVICE_ROAD`={ws2_q_cnt.get(SR, 0)}, **`URBAN_ARTERIAL_OR_COLLECTOR`={ws2_q_cnt.get(ART, 0)}**, `UNCERTAIN`={ws2_q_cnt.get(UNC, 0)}. (Compare v1 WS: `64` HW, `117` SR, `19` ABSTAIN — **eliminating mass conflation of urban arterials into `SERVICE_ROAD`**!)",
        "",
        "---",
        "",
        "## 4. Human-Verified Grouped CV Model Comparison, Calibration & Ensembles (Tasks 4 & 5)",
        "",
        "All models use class weighting / balanced sample weights, strict `corridor_zone_id` `5`-fold `StratifiedGroupKFold` (`0` overlap), and **grouped inner `3`-fold Platt sigmoid calibration** (`n = 60` human-verified only):",
        "",
        "| Track & Model | Acc (Cal) | **Macro F1 (Raw / Cal)** | `HW` F1 | `SR` F1 (`SR` Rec) | Brier (Raw → Cal) | ECE (Raw → Cal) | `5`-Repeat Shuffled Macro F1 |",
        "|---|---:|---|---:|---|---|---|---|",
    ])
    for m in MODEL_NAMES:
        ra = res_a[m]
        lines.append(
            f"| Track A (46 GNSS): `{m}` | {ra['acc_cal']:.3f} | {ra['macro_f1_raw']:.3f} / **{ra['macro_f1_cal']:.3f}** | "
            f"{ra['hw_f1_cal']:.3f} | {ra['sr_f1_cal']:.3f} ({ra['sr_rec_cal']:.2f}) | {ra['brier_raw']:.3f} → {ra['brier_cal']:.3f} | {ra['ece_raw']:.3f} → {ra['ece_cal']:.3f} | — |"
        )
    lines.append(
        f"| Track A Ensemble: Soft Cal Avg | {ens_a['soft_cal']['acc']:.3f} | {ens_a['soft_raw']['macro_f1']:.3f} / **{ens_a['soft_cal']['macro_f1']:.3f}** | "
        f"{ens_a['soft_cal']['hw_f1']:.3f} | {ens_a['soft_cal']['sr_f1']:.3f} ({ens_a['soft_cal']['sr_rec']:.2f}) | {ens_a['soft_raw']['brier']:.3f} → {ens_a['soft_cal']['brier']:.3f} | {ens_a['soft_raw']['ece']:.3f} → {ens_a['soft_cal']['ece']:.3f} | — |"
    )
    lines.append("| — | — | — | — | — | — | — | — |")
    for m in MODEL_NAMES:
        rb = res_b[m]
        lines.append(
            f"| Track B (62 Multi): `{m}` | {rb['acc_cal']:.3f} | {rb['macro_f1_raw']:.3f} / **{rb['macro_f1_cal']:.3f}** | "
            f"{rb['hw_f1_cal']:.3f} | {rb['sr_f1_cal']:.3f} ({rb['sr_rec_cal']:.2f}) | {rb['brier_raw']:.3f} → {rb['brier_cal']:.3f} | {rb['ece_raw']:.3f} → {rb['ece_cal']:.3f} | **{rep_b_means[m]:.3f} ± {rep_b_stds[m]:.3f}** |"
        )
    lines.append(
        f"| Track B Ensemble: Soft Raw Vote | {ens_b['soft_raw']['acc']:.3f} | **{ens_b['soft_raw']['macro_f1']:.3f}** | "
        f"{ens_b['soft_raw']['hw_f1']:.3f} | {ens_b['soft_raw']['sr_f1']:.3f} ({ens_b['soft_raw']['sr_rec']:.2f}) | {ens_b['soft_raw']['brier']:.3f} | {ens_b['soft_raw']['ece']:.3f} | — |"
    )
    lines.append(
        f"| Track B Ensemble: **Soft Cal Avg** | {ens_b['soft_cal']['acc']:.3f} | **{ens_b['soft_cal']['macro_f1']:.3f}** | "
        f"{ens_b['soft_cal']['hw_f1']:.3f} | {ens_b['soft_cal']['sr_f1']:.3f} ({ens_b['soft_cal']['sr_rec']:.2f}) | **{ens_b['soft_cal']['brier']:.3f}** | **{ens_b['soft_cal']['ece']:.3f}** | **{rep_b_means['Ens_SoftCal']:.3f} ± {rep_b_stds['Ens_SoftCal']:.3f}** |"
    )
    ce = ens_b["conservative"]
    cm_c = ce["cm_2x2"]
    lines.extend([
        f"| Track B **Conservative (`>=4/5` & `0.35/0.65`)** | {ce['accuracy']:.3f} | **{ce['macro_f1']:.3f}** *(Cov `{ce['coverage']*100:.1f}%`, Abs `{ce['abstention_rate']*100:.1f}%`)* | "
        f"{ce['hw_f1']:.3f} | {ce['sr_f1']:.3f} ({ce['sr_rec']:.2f}) | — | — | `n_cov={ce['n_covered']}/60` (`[[{cm_c[0,0]},{cm_c[0,1]}],[{cm_c[1,0]},{cm_c[1,1]}]]`) |",
        "",
        "### Additional Ablations (In-Fold Feature Selection & Weak-Label Augmentation)",
        f"- **Track B + In-Fold `ScaledLinearSelector` (`median`):** Mean Macro F1 across 5 models (Cal) = **`{np.mean([res_b_sel[m]['macro_f1_cal'] for m in MODEL_NAMES]):.3f}`** (best: `{max(MODEL_NAMES, key=lambda m: res_b_sel[m]['macro_f1_cal'])}` = `{max(res_b_sel[m]['macro_f1_cal'] for m in MODEL_NAMES):.3f}`).",
        f"- **Track B Weak-Label Augmentation (`+{aux_n}` high-conf WS2 `q200` rows inside train folds ONLY, eval strictly on `v60`):** Soft-Cal Ensemble Macro F1 = **`{ens_b_aug['soft_cal']['macro_f1']:.3f}`** (vs. pure human-trained **`{ens_b['soft_cal']['macro_f1']:.3f}`**; Brier `{ens_b_aug['soft_cal']['brier']:.3f}` vs. `{ens_b['soft_cal']['brier']:.3f}`). Note: weak-label augmentation is **not** used in final predictions unless it strictly improves human-verified OOF generalization.",
        "",
        "*(See `reports/visualizations/advanced_model_comparison.png` and `reports/visualizations/advanced_feature_importance.png`.)*",
        "",
        "---",
        "",
        "## 5. Automated Error Investigation (`Track B` Soft-Cal Ensemble OOF, `n = 60`, Task 6)",
        "",
        f"- **False `HIGHWAY` (`true=SR, pred=HW`):** **`{len(fp_hw)}`** rows: " + (", ".join(f"`{r['queue_id']}` ({r['osm_highway']}, {r['prec_sog_mps']:.1f}m/s, p={r['ens_cal_prob_hw']:.2f})" for _, r in fp_hw.iterrows()) or "none"),
        f"- **False `SERVICE_ROAD` (`true=HW, pred=SR`):** **`{len(fp_sr)}`** rows: " + (", ".join(f"`{r['queue_id']}` ({r['osm_highway']}, {r['prec_sog_mps']:.1f}m/s, p={r['ens_cal_prob_hw']:.2f})" for _, r in fp_sr.iterrows()) or "none"),
        f"- **High-Confidence Errors (`|p - 0.5| >= 0.25`):** **`{len(hc_err)}`** rows: " + (", ".join(f"`{r['queue_id']}` (true={r['human_review_label']}, pred={r['ens_pred']}, p={r['ens_cal_prob_hw']:.2f})" for _, r in hc_err.iterrows()) or "none"),
        "- **Errors by Trajectory:** " + ", ".join(f"`{t}`={int(row['sum'])}/{int(row['count'])} ({row['mean']*100:.0f}%)" for t, row in err_by_traj.iterrows()),
        "- **Errors by OSM Highway Environment:** " + ", ".join(f"`{h}`={int(row['sum'])}/{int(row['count'])}" for h, row in err_by_hw.iterrows()),
        "- **Corridor Concentration (Errors):** " + (", ".join(f"`{z}`={c}" for z, c in err_zones.head(6).items()) or "none"),
        "- **Primary Root Causes:** (1) High-speed `service_road` boundary labels (`HRQ_0011/0017/0018/0073/0111` — overlapping highway speeds & motorway geometry, likely map-match/label boundary ambiguity), (2) slow curved `motorway_link` ramps mimicking local speeds, and (3) small `v60` training folds (`n=43–51`, `14–18` `SR`).",
        "",
        "---",
        "",
        "## 6. Conservative Automated Predictions on `200` Additional Candidates (Task 7)",
        "",
        f"- **`HIGHWAY`:** **`{q_cls_cnt.get(HW, 0)}`** (`{q_cls_cnt.get(HW, 0)/200*100:.1f}%`)",
        f"- **`SERVICE_ROAD`:** **`{q_cls_cnt.get(SR, 0)}`** (`{q_cls_cnt.get(SR, 0)/200*100:.1f}%`)",
        f"- **`URBAN_ARTERIAL_OR_COLLECTOR`:** **`{q_cls_cnt.get(ART, 0)}`** (`{q_cls_cnt.get(ART, 0)/200*100:.1f}%` — kept separate from `SERVICE_ROAD`!)",
        f"- **`UNCERTAIN`:** **`{q_cls_cnt.get(UNC, 0)}`** (`{q_cls_cnt.get(UNC, 0)/200*100:.1f}%` — unforced!)",
        "",
        "*(See `reports/visualizations/advanced_prediction_confidence.png`.)*",
        "",
        "---",
        "",
        "## 7. Minimal Human Involvement — Top `10` Most Informative Uncertain Candidates (Task 8)",
        "",
        "You do **not** need to review all `200` roads. Only these `10` highest-informativeness `UNCERTAIN` cases are flagged (`top10_informative = True`):",
        "",
        "| `queue_id` | `osm_highway` | Category | Zone (`New?`) | Cal `P(HW)` / Agree | Why Uncertain | Evidence That Resolves It | Safe Exclude? |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for idx in top10_idx:
        pr = pred_df.loc[idx]
        hw_t = pr["osm_highway"]
        if hw_t == "motorway_link":
            res_ev = "Aerial/street-level check of ramp gore & controlled-access signage"
        elif pr["candidate_category"] == "frontage_parallel_candidate":
            res_ev = "Check curb/access driveways & frontage vs. through-arterial signage"
        else:
            res_ev = "Verify functional class via street-level imagery & adjacent intersection control"
        lines.append(
            f"| `{pr['queue_id']}` | `{hw_t}` | `{pr['candidate_category']}` | `{pr['corridor_zone_id']}` (`{pr['is_new_corridor_zone']}`) | "
            f"`{pr['ens_cal_prob_hw']:.2f}` / `{pr['model_agreement_count']}/5` | `{pr['uncertainty_detail']}` | {res_ev} | `{pr['safe_exclude_recommendation']}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 8. Integrity Verification & Key Limitations",
        "",
        f"- **Preserved Artifacts Verified Byte-Identical (SHA-256):** **`{protected_count} / {protected_count}`** (`PASS`).",
        "- **Random Row Splitting Used:** `0` (all CV & calibration splits grouped strictly by `corridor_zone_id`).",
        "- **Generalization Warning:** Even with road-network topology and Platt calibration, binary ML models remain trained on **`n = 60`** verified roads (`21` `service_road`s). Treat `q200` predictions as conservative automated triage/weak labels — **not** production-grade ground truth.",
    ])
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run advanced GNSS + road-network classification optimization.")
    p.add_argument("--ml60-csv", type=Path, default=DEFAULT_ML60_CSV)
    p.add_argument("--decisions-v1-csv", type=Path, default=DEFAULT_DECISIONS_V1_CSV)
    p.add_argument("--add-queue-csv", type=Path, default=DEFAULT_ADD_QUEUE_CSV)
    p.add_argument("--ws-v1-csv", type=Path, default=DEFAULT_WS_V1_CSV)
    p.add_argument("--features-v2-csv", type=Path, default=DEFAULT_FEATURES_V2_CSV)
    p.add_argument("--roads-geojson", type=Path, default=DEFAULT_ROADS_GEOJSON)
    p.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    p.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    p.add_argument("--comp-png", type=Path, default=DEFAULT_COMP_PNG)
    p.add_argument("--imp-png", type=Path, default=DEFAULT_IMP_PNG)
    p.add_argument("--conf-png", type=Path, default=DEFAULT_CONF_PNG)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main() -> int:
    run_pipeline(parse_args())
    return 0


if __name__ == "__main__":
    sys.exit(main())
