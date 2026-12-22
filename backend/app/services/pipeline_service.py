"""
End-to-End GNSS Map-Matching & Frozen Step 12 AI Classification Service (Step 13).

Reuses the exact project components directly (zero stubs, zero duplicated ML formulas):
  - `scripts/build_seattle_gnss_features_v2.py`: exact 33 causal precision-GNSS features
  - `scripts/run_seattle_map_matching.py`: exact directed-segment HMM + Viterbi map matcher
  - `scripts/advanced_gnss_classification_optimization.py`: exact 13 derived/causal GNSS
    features + 16 road geometry/topology/proximity features (exact Set A/F/G definitions)
  - `scripts/predict_road_class.py`: SHA-256-verified frozen Step 12 bundle loader and
    conservative inference pipeline (HIGHWAY, SERVICE_ROAD, URBAN_ARTERIAL_OR_COLLECTOR,
    UNCERTAIN).

Never modifies any frozen model, original dataset, or human label.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
import shapely
from shapely import STRtree
from shapely.geometry import mapping

from app.config import PROJECT_ROOT, settings
from app.services.inference_v2 import (
    LOCAL_STREET,
    OTHER_ROAD,
    compute_expected_gate_masks,
    predict_dataframe_step15,
)

SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

MAX_SAMPLE_EPOCHS = 100_000
MAX_UPLOAD_EPOCHS = 100_000
SAMPLE_CHUNK_SIZE = 25_000
RAW_SAMPLE_COLS = [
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
ALL_DISPLAY_CLASSES = (
    "HIGHWAY",
    "SERVICE_ROAD",
    "URBAN_ARTERIAL_OR_COLLECTOR",
    LOCAL_STREET,
    OTHER_ROAD,
    "UNCERTAIN",
)
RAW_ML_CLASSES = (
    "HIGHWAY",
    "SERVICE_ROAD",
    "URBAN_ARTERIAL_OR_COLLECTOR",
    "UNCERTAIN",
)

from advanced_gnss_classification_optimization import (  # noqa: E402
    ENG_GNSS_COLS,
    TRACK_A_COLS,
    angle_diff_180,
    geom_bearing_deg,
    geom_chord_length,
)
from build_seattle_gnss_features_v2 import (  # noqa: E402
    FEATURE_COLUMNS,
    compute_trajectory_features,
)
from predict_road_class import (  # noqa: E402
    load_verified_bundle,
    predict_dataframe,
    sha256_file,
)
from run_seattle_map_matching import (  # noqa: E402
    SEARCH_RADIUS_M,
    UTM_SEATTLE_CRS,
    WGS84_CRS,
    build_directed_road_segments,
    run_viterbi_on_stream,
)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(fv) or math.isinf(fv)) else fv


def _count_switches(seq: list[str]) -> int:
    if len(seq) < 2:
        return 0
    return sum(1 for a, b in zip(seq[:-1], seq[1:]) if a != b)


class IntegratedGNSSPipeline:
    """Thread-safe singleton hosting verified frozen Step 12 models and OSM spatial indices."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.manifest_path = Path(settings.MANIFEST_PATH)
        self.manifest_sha256 = sha256_file(self.manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))

        # Load & SHA-256 verify ALL 3 frozen Step 12 bundles
        self.bundles: dict[str, dict] = {}
        self.bundle_meta: dict[str, dict] = {}
        for tier in ("primary", "secondary", "baseline"):
            bundle, meta = load_verified_bundle(self.manifest_path, tier)
            self.bundles[tier] = bundle
            self.bundle_meta[tier] = meta

        # Preload Seattle OSM v2 road network (41,552 ways) for HMM + topology + GeoJSON overlay
        self.roads_geojson_path = Path(settings.ROADS_GEOJSON_PATH)
        roads_wgs = gpd.read_file(self.roads_geojson_path)[
            ["osm_id", "highway", "name", "other_tags", "road_class", "osm_service_subtype", "geometry"]
        ].copy()
        roads_wgs["oid"] = roads_wgs["osm_id"].astype(str)
        self.roads_wgs = roads_wgs
        self.roads_wgs_by_id = roads_wgs.set_index("oid")
        self.osm_road_count = int(len(roads_wgs))

        # Build HMM directed segments & spatial R-tree index using existing project code
        self.seg_geoms, self.seg_meta, self.seg_tree = build_directed_road_segments(roads_wgs)

        # Precompute UTM road geometry, endpoint adjacency graph & motorway proximity index
        self.roads_utm = roads_wgs.to_crs(UTM_SEATTLE_CRS).reset_index(drop=True)
        self.roads_utm_by_id = self.roads_utm.set_index("oid")
        self.node_to_ways: dict[tuple[int, int], list[tuple[str, str]]] = defaultdict(list)
        for oid, hw, geom in zip(self.roads_utm["oid"], self.roads_utm["highway"], self.roads_utm.geometry):
            if geom is None or geom.is_empty:
                continue
            geoms = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
            for ls in geoms:
                if len(ls.coords) >= 2:
                    for pt in (ls.coords[0], ls.coords[-1]):
                        self.node_to_ways[(int(round(pt[0])), int(round(pt[1])))].append((oid, str(hw)))

        hw_set = {"motorway", "motorway_link"}
        self.hw_utm = self.roads_utm.loc[self.roads_utm["highway"].isin(hw_set)].reset_index(drop=True)
        self.hw_tree = STRtree(self.hw_utm.geometry.values)
        self.hw_bearings = [geom_bearing_deg(g) for g in self.hw_utm.geometry]
        self.all_utm_tree = STRtree(self.roads_utm.geometry.values)
        self.tf_to_utm = Transformer.from_crs(WGS84_CRS, UTM_SEATTLE_CRS, always_xy=True)

        self._net_feat_cache: dict[str, dict[str, Any]] = {}
        self._sample_index_cache: list[dict[str, Any]] | None = None

    def model_catalog(self) -> dict[str, Any]:
        models_out = []
        for tier in ("primary", "secondary", "baseline"):
            m = self.bundle_meta[tier]
            b = self.bundles[tier]
            gv = m["grouped_validation"]
            models_out.append({
                "tier": tier,
                "is_default": tier == settings.DEFAULT_MODEL_TIER,
                "name": m["name"],
                "code": m["code"],
                "n_features": m["n_features"],
                "features": m["features"],
                "uses_osm_hw_tags": m["uses_osm_hw_tags"],
                "realtime_causal": m["realtime_causal"],
                "artifact_path": m["artifact_path"],
                "artifact_sha256": m["artifact_sha256"],
                "artifact_sha256_prefix": m["artifact_sha256"][:16],
                "model_names": b["model_names"],
                "conservative_policy": b["conservative_policy"],
                "validation_summary": {
                    "primary_5fold_macro_f1": round(gv["primary_5fold"]["macro_f1"], 4),
                    "primary_5fold_acc": round(gv["primary_5fold"]["accuracy"], 4),
                    "rep10_macro_f1_mean": round(gv["rep10"]["macro_f1_mean"], 4),
                    "rep10_macro_f1_std": round(gv["rep10"]["macro_f1_std"], 4),
                    "lozo_macro_f1": round(gv["lozo"]["macro_f1"], 4),
                    "lozo_acc": round(gv["lozo"]["accuracy"], 4),
                    "lozo_sr_recall": round(gv["lozo"]["sr_recall"], 4),
                    "lozo_cons_coverage": round(gv["lozo"]["conservative"]["coverage"], 4),
                    "lozo_cons_sel_acc": round(gv["lozo"]["conservative"]["sel_accuracy"], 4),
                    "loto_macro_f1": round(gv["loto"]["macro_f1"], 4),
                },
            })
        return {
            "manifest_path": self.manifest_path.as_posix(),
            "manifest_sha256": self.manifest_sha256,
            "default_tier": settings.DEFAULT_MODEL_TIER,
            "models_verified": len(self.bundles),
            "display_categories": list(ALL_DISPLAY_CLASSES),
            "missingness_policy": {
                "rule": "step15_physical_gate_provenance",
                "max_unexpected_missing_fraction": 0.20,
                "startup_epoch_threshold": 100,
                "low_speed_heading_gate_mps": 1.5,
                "confidence_cap_when_gated": "medium",
            },
            "max_sample_epochs": MAX_SAMPLE_EPOCHS,
            "models": models_out,
        }

    def list_sample_trajectories(self) -> list[dict[str, Any]]:
        if self._sample_index_cache is not None:
            return self._sample_index_cache
        sample_csv = Path(settings.SAMPLE_TRAJ_CSV)
        if not sample_csv.is_file():
            return []
        meta = pd.read_csv(sample_csv, usecols=["trajectory_id", "gps_week", "gps_tow_sec", "prec_sog_mps", "prec_ehpe_m"], low_memory=False)
        items = []
        for tid, grp in meta.groupby("trajectory_id", sort=True):
            dur = float(grp["gps_tow_sec"].max() - grp["gps_tow_sec"].min())
            items.append({
                "trajectory_id": str(tid),
                "total_epochs_10hz": int(len(grp)),
                "duration_sec": round(dur, 1),
                "mean_sog_mps": round(float(grp["prec_sog_mps"].mean()), 2),
                "mean_ehpe_m": round(float(grp["prec_ehpe_m"].mean()), 3),
                "recommended_slice_epochs": min(int(len(grp)), 3000),
            })
        self._sample_index_cache = items
        return items

    def load_sample_slice(self, trajectory_id: str, start_epoch: int = 0, max_epochs: int = 3000) -> pd.DataFrame:
        """
        Load a slice (up to MAX_SAMPLE_EPOCHS=100,000) using chunked streaming reads
        that discard `ref_*` columns immediately to bound memory usage.
        """
        if max_epochs < 100 or max_epochs > MAX_SAMPLE_EPOCHS:
            raise ValueError(f"max_epochs must be between 100 and {MAX_SAMPLE_EPOCHS} (got {max_epochs}).")
        if start_epoch < 0:
            raise ValueError(f"start_epoch must be >= 0 (got {start_epoch}).")
        sample_csv = Path(settings.SAMPLE_TRAJ_CSV)
        if not sample_csv.is_file():
            raise FileNotFoundError(f"Sample trajectories CSV missing: {sample_csv}")

        chunks: list[pd.DataFrame] = []
        for chunk in pd.read_csv(sample_csv, usecols=RAW_SAMPLE_COLS, chunksize=SAMPLE_CHUNK_SIZE, low_memory=False):
            matched = chunk[chunk["trajectory_id"] == trajectory_id]
            if not matched.empty:
                chunks.append(matched.copy())
        if not chunks:
            raise KeyError(f"Unknown sample trajectory_id: {trajectory_id}")
        sub = pd.concat(chunks, ignore_index=True).sort_values(["gps_week", "gps_tow_sec"]).reset_index(drop=True)
        start = min(start_epoch, len(sub) - 1)
        end = min(len(sub), start + max_epochs)
        return sub.iloc[start:end].reset_index(drop=True)

    def parse_and_validate_gnss_df(self, raw_df: pd.DataFrame, default_traj_id: str) -> tuple[pd.DataFrame, dict[str, Any]]:
        """
        Validate & standardize Amazon standardized CSV or generic GNSS CSV/JSON into
        the canonical columns expected by `compute_trajectory_features`.
        Raises ValueError on malformed schemas or invalid coordinate ranges (never fabricates).
        """
        if raw_df.empty or len(raw_df) < 12:
            raise ValueError("GNSS trajectory must contain at least 12 ordered epochs.")
        if len(raw_df) > MAX_UPLOAD_EPOCHS:
            raise ValueError(
                f"GNSS trajectory exceeds maximum safe limit of {MAX_UPLOAD_EPOCHS:,} epochs (got {len(raw_df):,})."
            )

        col_map = {
            "lat": "prec_lat_deg",
            "latitude": "prec_lat_deg",
            "lon": "prec_lon_deg",
            "longitude": "prec_lon_deg",
            "alt": "prec_alt_m",
            "altitude": "prec_alt_m",
            "sog": "prec_sog_mps",
            "speed_mps": "prec_sog_mps",
            "cog": "prec_cog_deg",
            "heading_deg": "prec_cog_deg",
            "ehpe": "prec_ehpe_m",
            "evpe": "prec_evpe_m",
            "vert_vel": "prec_vert_vel_mps",
            "pos_mode": "prec_pos_mode",
        }
        df = raw_df.copy()
        for src_c, dst_c in col_map.items():
            if src_c in df.columns and dst_c not in df.columns:
                df[dst_c] = df[src_c]

        for req in ("prec_lat_deg", "prec_lon_deg"):
            if req not in df.columns:
                raise ValueError(f"Missing required coordinate column '{req}' (or alias 'lat'/'lon').")

        if "trajectory_id" not in df.columns:
            df["trajectory_id"] = default_traj_id
        else:
            df["trajectory_id"] = df["trajectory_id"].fillna(default_traj_id).astype(str)

        # Numeric coercions & hard geographic validation
        df["prec_lat_deg"] = pd.to_numeric(df["prec_lat_deg"], errors="coerce")
        df["prec_lon_deg"] = pd.to_numeric(df["prec_lon_deg"], errors="coerce")
        if df["prec_lat_deg"].isna().any() or df["prec_lon_deg"].isna().any():
            raise ValueError("Trajectory contains missing or non-numeric latitude/longitude values.")
        if not np.isfinite(df["prec_lat_deg"].to_numpy(dtype=np.float64)).all() or not np.isfinite(df["prec_lon_deg"].to_numpy(dtype=np.float64)).all():
            raise ValueError("Trajectory contains infinite latitude/longitude values.")
        if not ((df["prec_lat_deg"] >= -90.0) & (df["prec_lat_deg"] <= 90.0)).all():
            raise ValueError("Latitude out of valid WGS-84 range [-90, 90].")
        if not ((df["prec_lon_deg"] >= -180.0) & (df["prec_lon_deg"] <= 180.0)).all():
            raise ValueError("Longitude out of valid WGS-84 range [-180, 180].")

        # Timestamps: require gps_week + gps_tow_sec OR timestamp (no invented spacing if malformed)
        if "gps_week" in df.columns and "gps_tow_sec" in df.columns:
            wk_num = pd.to_numeric(df["gps_week"], errors="coerce")
            tow_num = pd.to_numeric(df["gps_tow_sec"], errors="coerce")
            if wk_num.isna().any() or tow_num.isna().any():
                raise ValueError("Invalid gps_week or gps_tow_sec values.")
            if not np.isfinite(wk_num.to_numpy(dtype=np.float64)).all() or not np.isfinite(tow_num.to_numpy(dtype=np.float64)).all():
                raise ValueError("Infinite gps_week or gps_tow_sec values.")
            df["gps_week"] = wk_num.astype(np.int64)
            df["gps_tow_sec"] = tow_num.astype(np.float64)
        elif "timestamp" in df.columns:
            ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
            if ts.isna().any():
                raise ValueError("Invalid timestamp values; must be ISO-8601 parseable.")
            gps_epoch = pd.Timestamp("1980-01-06T00:00:00Z")
            secs = (ts - gps_epoch).dt.total_seconds()
            df["gps_week"] = (secs // 604800).astype(np.int64)
            df["gps_tow_sec"] = (secs % 604800).astype(np.float64)
        else:
            raise ValueError("Missing timestamp columns: supply ('gps_week', 'gps_tow_sec') or 'timestamp'.")

        # Preserve genuine NaN for optional numeric channels — NEVER fabricate values!
        for opt_c in ("prec_alt_m", "prec_sog_mps", "prec_cog_deg", "prec_vert_vel_mps", "prec_ehpe_m", "prec_evpe_m", "prec_pos_mode"):
            if opt_c in df.columns:
                df[opt_c] = pd.to_numeric(df[opt_c], errors="coerce")
            else:
                df[opt_c] = np.nan

        df = df.sort_values(["gps_week", "gps_tow_sec"]).drop_duplicates(subset=["gps_week", "gps_tow_sec"], keep="first").reset_index(drop=True)
        if len(df) < 12:
            raise ValueError("Fewer than 12 unique timestamped epochs remain after deduplication.")

        dt_arr = np.diff(df["gps_tow_sec"].to_numpy(dtype=np.float64))
        pos_dt = dt_arr[dt_arr > 0]
        median_dt = float(np.median(pos_dt)) if len(pos_dt) else float("nan")
        dur_sec = float(df["gps_tow_sec"].iloc[-1] - df["gps_tow_sec"].iloc[0])

        ehpe_s = df["prec_ehpe_m"].dropna()
        evpe_s = df["prec_evpe_m"].dropna()
        sog_s = df["prec_sog_mps"].dropna()
        bbox = {
            "min_lat": round(float(df["prec_lat_deg"].min()), 7),
            "max_lat": round(float(df["prec_lat_deg"].max()), 7),
            "min_lon": round(float(df["prec_lon_deg"].min()), 7),
            "max_lon": round(float(df["prec_lon_deg"].max()), 7),
        }
        error_stats = {
            "median_dt_sec": _safe_float(round(median_dt, 4)),
            "duration_sec": _safe_float(round(dur_sec, 2)),
            "mean_ehpe_m": _safe_float(round(float(ehpe_s.mean()), 3)) if len(ehpe_s) else None,
            "p95_ehpe_m": _safe_float(round(float(ehpe_s.quantile(0.95)), 3)) if len(ehpe_s) else None,
            "max_ehpe_m": _safe_float(round(float(ehpe_s.max()), 3)) if len(ehpe_s) else None,
            "mean_evpe_m": _safe_float(round(float(evpe_s.mean()), 3)) if len(evpe_s) else None,
            "mean_sog_mps": _safe_float(round(float(sog_s.mean()), 3)) if len(sog_s) else None,
            "missing_sog_count": int(df["prec_sog_mps"].isna().sum()),
            "missing_cog_count": int(df["prec_cog_deg"].isna().sum()),
            "missing_ehpe_count": int(df["prec_ehpe_m"].isna().sum()),
            "bbox": bbox,
        }
        return df, error_stats

    def parse_csv_bytes(self, raw_bytes: bytes, default_traj_id: str) -> tuple[pd.DataFrame, dict[str, Any]]:
        try:
            text = raw_bytes.decode("utf-8-sig")
            df = pd.read_csv(io.StringIO(text), low_memory=False)
        except Exception as exc:
            raise ValueError(f"Failed to parse CSV upload: {exc}") from exc
        return self.parse_and_validate_gnss_df(df, default_traj_id)

    def _compute_road_network_features_for_id(self, oid: str) -> dict[str, Any]:
        if oid in self._net_feat_cache:
            return self._net_feat_cache[oid]

        hw_set = {"motorway", "motorway_link"}
        local_set = {"service", "residential", "tertiary"}
        art_set = {"primary", "secondary", "primary_link", "secondary_link", "tertiary_link", "trunk", "trunk_link"}

        if oid not in self.roads_utm_by_id.index:
            res = {
                "road_length_m": np.nan,
                "way_sinuosity": np.nan,
                "conn_total_neighbors": 0.0,
                "conn_hw_neighbors": 0.0,
                "conn_local_neighbors": 0.0,
                "conn_hw_fraction": 0.0,
                "conn_local_fraction": 0.0,
                "junction_density_per_100m": 0.0,
                "prox_min_mw_dist_m": 999.0,
                "prox_min_mw_dist_m_cap200": 200.0,
                "prox_hw_ways_within_30m": 0.0,
                "prox_mw_parallel_int": 0.0,
                "prox_parallel_nonhw_within_15m_int": 0.0,
            }
            self._net_feat_cache[oid] = res
            return res

        row = self.roads_utm_by_id.loc[oid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        geom = row.geometry
        len_m = float(geom.length)
        chord_m = geom_chord_length(geom)
        sinuosity = min(len_m / max(chord_m, 1.0), 5.0) if not math.isnan(chord_m) else np.nan
        my_brg = geom_bearing_deg(geom)

        neigh: dict[str, str] = {}
        geoms = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
        for ls in geoms:
            if len(ls.coords) >= 2:
                for pt in (ls.coords[0], ls.coords[-1]):
                    cx, cy = int(round(pt[0])), int(round(pt[1]))
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            for noid, nhw in self.node_to_ways.get((cx + dx, cy + dy), []):
                                if noid != oid:
                                    neigh[noid] = nhw

        n_tot = len(neigh)
        n_hw = sum(1 for h in neigh.values() if h in hw_set)
        n_loc = sum(1 for h in neigh.values() if h in local_set)

        d_min = 999.0
        best_ang = float("nan")
        n_hw30 = 0
        for idx in self.hw_tree.query(geom.buffer(200.0)):
            if str(self.hw_utm.iloc[idx]["oid"]) == oid:
                continue
            d = float(geom.distance(self.hw_utm.iloc[idx].geometry))
            if d <= 30.0:
                n_hw30 += 1
            if d < d_min:
                d_min = d
                best_ang = angle_diff_180(my_brg, self.hw_bearings[int(idx)])

        mw_par = int((not math.isnan(best_ang)) and (best_ang <= 25.0))
        par_nonhw = 0
        for idx in self.all_utm_tree.query(geom.buffer(15.0)):
            other = self.roads_utm.iloc[idx]
            if str(other["oid"]) == oid or str(other["highway"]) in hw_set:
                continue
            if float(geom.distance(other.geometry)) <= 15.0:
                ang = angle_diff_180(my_brg, geom_bearing_deg(other.geometry))
                if (not math.isnan(ang)) and ang <= 25.0:
                    par_nonhw = 1
                    break

        res = {
            "road_length_m": len_m,
            "way_sinuosity": sinuosity,
            "conn_total_neighbors": float(n_tot),
            "conn_hw_neighbors": float(n_hw),
            "conn_local_neighbors": float(n_loc),
            "conn_hw_fraction": n_hw / max(n_tot, 1),
            "conn_local_fraction": n_loc / max(n_tot, 1),
            "junction_density_per_100m": (n_tot / max(len_m, 10.0)) * 100.0,
            "prox_min_mw_dist_m": d_min,
            "prox_min_mw_dist_m_cap200": min(d_min, 200.0),
            "prox_hw_ways_within_30m": float(n_hw30),
            "prox_mw_parallel_int": float(mw_par),
            "prox_parallel_nonhw_within_15m_int": float(par_nonhw),
        }
        self._net_feat_cache[oid] = res
        return res

    def _compute_gnss_features_exact(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute all 46 Set A GNSS features (33 exact v2 base + 13 derived/causal 10 s stats).
        Zero reference GNSS, zero coordinates in feature output, zero fabricated values.
        """
        if len(df) < 60:
            raise ValueError(
                f"At least 60 ordered 10 Hz epochs are required for complete causal 5 s feature windows (got {len(df)})."
            )
        if "prec_pos_mode" not in df.columns or df["prec_pos_mode"].isna().any():
            raise ValueError(
                "Missing required 'prec_pos_mode' channel values; refusing to fabricate receiver mode values."
            )
        try:
            base_feat, _ = compute_trajectory_features(df)
        except (AssertionError, TypeError, ValueError) as exc:
            raise ValueError(
                f"GNSS trajectory incompatible with exact 10 Hz Step 12 feature extraction: {exc}"
            ) from exc
        out = base_feat[FEATURE_COLUMNS].copy().reset_index(drop=True)

        # 3 strictly causal [t-10s, t] trajectory distribution stats (100 rows at 10 Hz)
        sog_arr = out["prec_sog_mps"].to_numpy(dtype=np.float64)
        acc_arr = np.abs(out["accel_1s_mps2"].to_numpy(dtype=np.float64))
        cgr_arr = out["cog_rate_1s_deg_s"].to_numpy(dtype=np.float64)
        n = len(out)
        sog_p90p10 = np.full(n, np.nan, dtype=np.float64)
        acc_abs_m = np.full(n, np.nan, dtype=np.float64)
        cgr_p90 = np.full(n, np.nan, dtype=np.float64)
        for i in range(n):
            lo = max(0, i - 100)
            ws = sog_arr[lo : i + 1]
            wa = acc_arr[lo : i + 1]
            wc = cgr_arr[lo : i + 1]
            ws = ws[~np.isnan(ws)]
            wa = wa[~np.isnan(wa)]
            wc = wc[~np.isnan(wc)]
            if len(ws) >= 10:
                sog_p90p10[i] = float(np.percentile(ws, 90) - np.percentile(ws, 10))
            if len(wa) >= 10:
                acc_abs_m[i] = float(np.mean(wa))
            if len(wc) >= 10:
                cgr_p90[i] = float(np.percentile(wc, 90))

        out["sog_p90_p10_10s_mps"] = sog_p90p10
        out["accel_abs_mean_10s_mps2"] = acc_abs_m
        out["cog_rate_p90_10s_deg_s"] = cgr_p90

        # 10 exact derived kinematic ratios from Step 10/12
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

        # Keep exact column order & guard infinities honestly
        out = out[TRACK_A_COLS].replace([np.inf, -np.inf], np.nan)
        return out

    def prepare_shared_context(
        self,
        raw_df: pd.DataFrame,
        trajectory_id: str,
        stride: int = 10,
    ) -> dict[str, Any]:
        """
        Execute Stages 3-6 ONCE per trajectory so `compare_all_models=True` reuses
        identical causal GNSS features, physical low-speed gate masks, HMM Viterbi
        matches, nearest-road baseline, and road-network topology/proximity features.
        """
        step = max(1, stride)
        df = raw_df.sort_values(["gps_week", "gps_tow_sec"]).reset_index(drop=True)
        df["trajectory_id"] = trajectory_id

        # Stage 3: Exact causal GNSS feature extraction (46 features)
        t0 = time.perf_counter()
        gnss_feats = self._compute_gnss_features_exact(df)
        gnss_feat_sec = time.perf_counter() - t0

        # Anchor indices match run_viterbi_on_stream decimation step
        anchor_idx = np.arange(0, len(df), step)
        if anchor_idx[-1] != len(df) - 1:
            anchor_idx = np.append(anchor_idx, len(df) - 1)

        # Compute exact physical low-speed / minimal-displacement gate masks for missingness provenance
        t_gate = time.perf_counter()
        gate_info = compute_expected_gate_masks(df, anchor_idx)
        gate_mask_sec = time.perf_counter() - t_gate

        # Stage 4 & 5: Nearest-Road Baseline + HMM Viterbi Map Matching (reusing project code!)
        t_hmm = time.perf_counter()
        lons = df["prec_lon_deg"].to_numpy(dtype=np.float64)
        lats = df["prec_lat_deg"].to_numpy(dtype=np.float64)
        ux, uy = self.tf_to_utm.transform(lons, lats)
        sogs = df["prec_sog_mps"].fillna(0.0).to_numpy(dtype=np.float64)
        cogs = df["prec_cog_deg"].to_numpy(dtype=np.float64)

        with self.lock:
            hmm_out = run_viterbi_on_stream(
                ux=ux,
                uy=uy,
                sogs=sogs,
                cogs=cogs,
                tree=self.seg_tree,
                road_geoms=self.seg_geoms,
                road_meta=self.seg_meta,
                search_radius=SEARCH_RADIUS_M,
                step_sample=step,
            )

        pts_anchor = shapely.points(ux[anchor_idx], uy[anchor_idx])
        near_seg_idx = self.seg_tree.nearest(pts_anchor)
        near_dists = shapely.distance(pts_anchor, self.seg_geoms[near_seg_idx])
        near_osm_ids = [self.seg_meta[int(si)]["osm_id"] for si in near_seg_idx]
        near_hws = [self.seg_meta[int(si)]["highway"] for si in near_seg_idx]

        hmm_osm_ids = [str(hmm_out["osm_id"][i]) for i in anchor_idx]
        hmm_hws = [str(hmm_out["highway"][i]) for i in anchor_idx]
        hmm_names = [str(hmm_out["name"][i]) for i in anchor_idx]
        hmm_snaps = [float(hmm_out["dist"][i]) for i in anchor_idx]
        hmm_confs = [float(hmm_out["conf"][i]) for i in anchor_idx]
        hmm_ambigs = [float(hmm_out["ambig"][i]) for i in anchor_idx]
        hmm_sec = time.perf_counter() - t_hmm

        sw_nearest = _count_switches(near_osm_ids)
        sw_hmm = _count_switches(hmm_osm_ids)
        sw_red_pct = (100.0 * (sw_nearest - sw_hmm) / sw_nearest) if sw_nearest > 0 else 0.0

        # Stage 6: Road Geometry, Topology & Proximity Features on matched anchors
        t_net = time.perf_counter()
        net_rows = []
        with self.lock:
            for idx_pos, oid in enumerate(hmm_osm_ids):
                nf = dict(self._compute_road_network_features_for_id(oid))
                nf["osm_highway"] = hmm_hws[idx_pos]
                nf["prec_snap_dist_m"] = hmm_snaps[idx_pos]
                nf["prec_conf_score"] = hmm_confs[idx_pos]
                net_rows.append(nf)
        net_df = pd.DataFrame(net_rows)
        anchor_feats = pd.concat([gnss_feats.iloc[anchor_idx].reset_index(drop=True), net_df.reset_index(drop=True)], axis=1)
        anchor_feats["trajectory_id"] = trajectory_id
        net_feat_sec = time.perf_counter() - t_net

        # Deterministic digest proving Set A / Set F / Set G received identical anchor inputs
        sig_payload = "|".join(
            f"{int(anchor_idx[k])}:{df.at[int(anchor_idx[k]), 'gps_tow_sec']:.3f}:{hmm_osm_ids[k]}"
            for k in range(len(anchor_idx))
        )
        context_digest = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:16]

        # Precompute compact raw-anchor attributes needed for serialization
        anchor_raw = [
            {
                "epoch_idx": int(raw_i),
                "gps_week": int(df.at[raw_i, "gps_week"]),
                "gps_tow_sec": round(float(df.at[raw_i, "gps_tow_sec"]), 3),
                "lat_deg": round(float(df.at[raw_i, "prec_lat_deg"]), 7),
                "lon_deg": round(float(df.at[raw_i, "prec_lon_deg"]), 7),
                "sog_mps": _safe_float(round(float(df.at[raw_i, "prec_sog_mps"]), 3)) if pd.notna(df.at[raw_i, "prec_sog_mps"]) else None,
                "cog_deg": _safe_float(round(float(df.at[raw_i, "prec_cog_deg"]), 2)) if pd.notna(df.at[raw_i, "prec_cog_deg"]) else None,
                "ehpe_m": _safe_float(round(float(df.at[raw_i, "prec_ehpe_m"]), 3)) if pd.notna(df.at[raw_i, "prec_ehpe_m"]) else None,
                "evpe_m": _safe_float(round(float(df.at[raw_i, "prec_evpe_m"]), 3)) if pd.notna(df.at[raw_i, "prec_evpe_m"]) else None,
            }
            for raw_i in anchor_idx
        ]
        ehpe_valid = [a["ehpe_m"] for a in anchor_raw if a["ehpe_m"] is not None]

        return {
            "trajectory_id": trajectory_id,
            "n_epochs": int(len(df)),
            "stride": step,
            "anchor_idx": anchor_idx,
            "anchor_raw": anchor_raw,
            "anchor_feats": anchor_feats,
            "gate_info": gate_info,
            "near_osm_ids": near_osm_ids,
            "near_hws": near_hws,
            "near_dists": near_dists,
            "hmm_osm_ids": hmm_osm_ids,
            "hmm_hws": hmm_hws,
            "hmm_names": hmm_names,
            "hmm_snaps": hmm_snaps,
            "hmm_confs": hmm_confs,
            "hmm_ambigs": hmm_ambigs,
            "sw_nearest": int(sw_nearest),
            "sw_hmm": int(sw_hmm),
            "sw_red_pct": round(sw_red_pct, 2),
            "mean_ehpe_m": round(float(np.mean(ehpe_valid)), 3) if ehpe_valid else None,
            "mean_nearest_snap_m": round(float(np.mean(near_dists)), 3),
            "mean_hmm_snap_m": round(float(np.mean(hmm_snaps)), 3),
            "mean_hmm_conf": round(float(np.mean(hmm_confs)), 4),
            "context_digest": context_digest,
            "timings": {
                "gnss_feat_sec": round(gnss_feat_sec, 4),
                "gate_mask_sec": round(gate_mask_sec, 4),
                "hmm_sec": round(hmm_sec, 4),
                "net_feat_sec": round(net_feat_sec, 4),
                "total_shared_sec": round(gnss_feat_sec + gate_mask_sec + hmm_sec + net_feat_sec, 4),
            },
        }

    def classify_with_context(
        self,
        ctx: dict[str, Any],
        model_tier: str = "primary",
        use_step15_rules: bool = True,
    ) -> dict[str, Any]:
        """Run Stages 7-8 using a precomputed shared HMM + feature context."""
        if model_tier not in self.bundles:
            raise ValueError(f"Unknown model_tier '{model_tier}'. Choose from ['primary', 'secondary', 'baseline'].")
        bundle = self.bundles[model_tier]
        bmeta = self.bundle_meta[model_tier]

        t_inf = time.perf_counter()
        if use_step15_rules:
            pred_df = predict_dataframe_step15(ctx["anchor_feats"], bundle, gate_info=ctx["gate_info"])
        else:
            pred_df = predict_dataframe(ctx["anchor_feats"], bundle)
        inf_sec = time.perf_counter() - t_inf

        trajectory_id = ctx["trajectory_id"]
        anchor_raw = ctx["anchor_raw"]
        point_rows = []
        for pos, araw in enumerate(anchor_raw):
            pr = pred_df.iloc[pos]
            disp_cls = str(pr["predicted_class"])
            raw_ml_cls = str(pr["raw_ml_class"]) if "raw_ml_class" in pred_df.columns else disp_cls
            exp_miss = int(pr["expected_gated_missing_count"]) if "expected_gated_missing_count" in pred_df.columns else 0
            unexp_miss = int(pr["unexpected_missing_count"]) if "unexpected_missing_count" in pred_df.columns else int(pr["missing_feature_count"])
            miss_status = str(pr["missingness_status"]) if "missingness_status" in pred_df.columns else "legacy_step12"
            point_rows.append({
                "trajectory_id": trajectory_id,
                **araw,
                "nearest_osm_id": ctx["near_osm_ids"][pos],
                "nearest_highway": ctx["near_hws"][pos],
                "nearest_snap_dist_m": round(float(ctx["near_dists"][pos]), 3),
                "matched_osm_id": ctx["hmm_osm_ids"][pos],
                "matched_highway": ctx["hmm_hws"][pos],
                "matched_name": ctx["hmm_names"][pos],
                "snap_distance_m": round(ctx["hmm_snaps"][pos], 3),
                "hmm_confidence": round(ctx["hmm_confs"][pos], 4),
                "ambiguity_margin_m": round(ctx["hmm_ambigs"][pos], 3),
                "raw_ml_class": raw_ml_cls,
                "predicted_class": disp_cls,
                "prob_highway": _safe_float(pr["prob_highway"]),
                "prob_service_road": _safe_float(pr["prob_service_road"]),
                "model_agreement_count": int(pr["model_agreement_count"]),
                "confidence_level": str(pr["confidence_level"]),
                "missing_feature_count": int(pr["missing_feature_count"]),
                "expected_gated_missing_count": exp_miss,
                "unexpected_missing_count": unexp_miss,
                "missingness_status": miss_status,
                "abstention_reason": str(pr["abstention_reason"]),
            })

        class_counts = {c: sum(1 for p in point_rows if p["predicted_class"] == c) for c in ALL_DISPLAY_CLASSES}
        raw_ml_counts = {c: sum(1 for p in point_rows if p["raw_ml_class"] == c) for c in RAW_ML_CLASSES}
        miss_status_counts: dict[str, int] = defaultdict(int)
        for p in point_rows:
            miss_status_counts[p["missingness_status"]] += 1

        # Replaying identical input with the same model and options replaces one logical run.
        fingerprint = (trajectory_id, model_tier, ctx["stride"], ctx["n_epochs"],
                       ctx["context_digest"], use_step15_rules, self.manifest_sha256,
                       bmeta["artifact_sha256"], point_rows)
        run_id = hashlib.sha256(json.dumps(fingerprint, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
        run_meta = {
            "run_id": f"RUN_{run_id}",
            "trajectory_id": trajectory_id,
            "model_tier": model_tier,
            "model_name": bundle["name"],
            "manifest_sha256": self.manifest_sha256,
            "bundle_sha256": bmeta["artifact_sha256"],
            "n_epochs": ctx["n_epochs"],
            "n_anchors": int(len(point_rows)),
            "road_switches_nearest": ctx["sw_nearest"],
            "road_switches_hmm": ctx["sw_hmm"],
            "switch_reduction_pct": ctx["sw_red_pct"],
            "mean_ehpe_m": ctx["mean_ehpe_m"],
            "mean_nearest_snap_m": ctx["mean_nearest_snap_m"],
            "mean_hmm_snap_m": ctx["mean_hmm_snap_m"],
            "mean_hmm_conf": ctx["mean_hmm_conf"],
            "class_counts_json": class_counts,
            "summary_json": {
                "n_features": len(bundle["feature_columns"]),
                "stride": ctx["stride"],
                "unique_nearest_roads": len(set(ctx["near_osm_ids"])),
                "unique_hmm_roads": len(set(ctx["hmm_osm_ids"])),
                "disagree_nearest_vs_hmm": sum(1 for a, b in zip(ctx["near_osm_ids"], ctx["hmm_osm_ids"]) if a != b),
                "uses_osm_hw_tags": bool(bmeta["uses_osm_hw_tags"]),
                "context_digest": ctx["context_digest"],
                "hmm_runs_executed": 1,
                "inference_rule_mode": "step15_missingness_aware_display" if use_step15_rules else "step12_legacy",
                "raw_ml_class_counts": raw_ml_counts,
                "missingness_status_counts": dict(miss_status_counts),
                "shared_timings": ctx["timings"],
                "inference_sec": round(inf_sec, 4),
            },
        }
        return {"run_meta": run_meta, "points": point_rows}

    def process_trajectory_multi(
        self,
        raw_df: pd.DataFrame,
        trajectory_id: str,
        model_tiers: list[str],
        stride: int = 10,
        use_step15_rules: bool = True,
    ) -> dict[str, Any]:
        """Run shared feature extraction + HMM ONCE, then infer all requested model tiers."""
        ctx = self.prepare_shared_context(raw_df, trajectory_id=trajectory_id, stride=stride)
        by_tier: dict[str, dict[str, Any]] = {}
        inf_secs: dict[str, float] = {}
        for tier in model_tiers:
            res = self.classify_with_context(ctx, model_tier=tier, use_step15_rules=use_step15_rules)
            by_tier[tier] = res
            inf_secs[tier] = res["run_meta"]["summary_json"]["inference_sec"]
        return {
            "results_by_tier": by_tier,
            "context_digest": ctx["context_digest"],
            "shared_timings": ctx["timings"],
            "inference_sec_by_tier": inf_secs,
            "hmm_runs_executed": 1,
        }

    def process_trajectory(
        self,
        raw_df: pd.DataFrame,
        trajectory_id: str,
        model_tier: str = "primary",
        stride: int = 10,
        use_step15_rules: bool = True,
    ) -> dict[str, Any]:
        """Execute full 8-stage pipeline for one model tier (delegates to shared context)."""
        multi = self.process_trajectory_multi(
            raw_df,
            trajectory_id=trajectory_id,
            model_tiers=[model_tier],
            stride=stride,
            use_step15_rules=use_step15_rules,
        )
        return multi["results_by_tier"][model_tier]

    def get_matched_roads_geojson(self, osm_ids: list[str], class_by_osm: dict[str, str]) -> dict[str, Any]:
        """Build GeoJSON FeatureCollection for all matched OSM road geometries on the map."""
        features = []
        seen = set()
        for oid in osm_ids:
            if not oid or oid in seen or oid not in self.roads_wgs_by_id.index:
                continue
            seen.add(oid)
            row = self.roads_wgs_by_id.loc[oid]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            features.append({
                "type": "Feature",
                "geometry": mapping(row.geometry),
                "properties": {
                    "osm_id": oid,
                    "highway": "" if pd.isna(row["highway"]) else str(row["highway"]),
                    "name": "" if pd.isna(row["name"]) else str(row["name"]),
                    "predicted_class": class_by_osm.get(oid, "UNCERTAIN"),
                },
            })
        return {"type": "FeatureCollection", "features": features}
