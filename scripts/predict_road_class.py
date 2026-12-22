"""
Reproducible Final Inference Pipeline — Seattle GNSS Road Classification Prototype (Step 12).

Official Project Title:
    DEVELOPING MAP-MATCHING: AI-ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD

Loads one of the three frozen Step 12 ensemble bundles (default: `primary` = Tag-Free Multi,
Set F, 50 features), verifies SHA-256 integrity against `seattle_final_models_manifest_v1.json`,
validates required feature schemas, enforces missing/invalid feature safeguards so missing
inputs NEVER produce misleading confidence, separates `URBAN_ARTERIAL_OR_COLLECTOR` when
road-context attributes are supplied, and emits conservative `UNCERTAIN` when agreement or
probability gates are not met.

Usage:
    uv run python scripts/predict_road_class.py --input-csv <features.csv> --output-csv <preds.csv>
    uv run python scripts/predict_road_class.py --model-tier secondary --input-csv ... --output-csv ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

DEFAULT_MANIFEST = Path("ml/models/seattle_final_models_manifest_v1.json")
HW = "HIGHWAY"
SR = "SERVICE_ROAD"
ART = "URBAN_ARTERIAL_OR_COLLECTOR"
UNC = "UNCERTAIN"

MAX_MISSING_FRACTION = 0.20
CORE_REQUIRED_NONNULL = ("prec_sog_mps", "sog_roll10s_mean_mps")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_verified_bundle(manifest_path: Path, model_tier: str) -> tuple[dict, dict]:
    """Load frozen model bundle and verify exact SHA-256 digest from manifest."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Model manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if model_tier not in manifest["models"]:
        raise ValueError(f"Unknown model_tier '{model_tier}'. Choose from {sorted(manifest['models'].keys())}.")
    meta = manifest["models"][model_tier]
    art_path = Path(meta["artifact_path"])
    if not art_path.is_file():
        raise FileNotFoundError(f"Frozen model artifact not found: {art_path}")
    actual_sha = sha256_file(art_path)
    if actual_sha != meta["artifact_sha256"]:
        raise RuntimeError(
            f"SHA-256 integrity mismatch for {art_path}! expected={meta['artifact_sha256'][:16]} actual={actual_sha[:16]}"
        )
    bundle = joblib.load(art_path)
    if bundle["feature_columns"] != meta["features"]:
        raise RuntimeError("Bundle feature schema does not match manifest schema!")
    return bundle, meta


def parse_optional_float(val: object) -> float:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return float("nan")
    s = str(val).strip()
    if s == "" or s.lower() == "nan":
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def is_urban_arterial_context(row: pd.Series, prob_hw: float, prob_hi: float) -> tuple[bool, str]:
    """
    Separate non-highway urban arterial/collector roads when optional road-context columns
    are supplied, preventing forced binary misclassification as SERVICE_ROAD.
    """
    if "osm_highway" not in row.index:
        return False, ""
    hw = str(row.get("osm_highway", "")).strip().lower()
    if hw not in {"primary", "secondary", "tertiary"}:
        return False, ""
    if prob_hw >= prob_hi:
        return False, ""
    d_mw = parse_optional_float(row.get("prox_min_mw_dist_m"))
    mw_par = str(row.get("prox_mw_parallel_int", "0")).strip().lower() in {"1", "1.0", "true"}
    if not math.isnan(d_mw) and d_mw > 60.0:
        return True, f"urban_{hw}_away_from_mw({d_mw:.0f}m)"
    if not math.isnan(d_mw) and not mw_par:
        return True, f"urban_{hw}_cross_street"
    return False, ""


def predict_dataframe(
    df: pd.DataFrame,
    bundle: dict,
    max_missing_fraction: float = MAX_MISSING_FRACTION,
) -> pd.DataFrame:
    """Run conservative, schema-validated ensemble inference on a feature DataFrame."""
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

    n_feats = len(req_cols)
    miss_cnt = np.isnan(X).sum(axis=1)
    miss_frac = miss_cnt / max(n_feats, 1)

    core_idx = [req_cols.index(c) for c in CORE_REQUIRED_NONNULL if c in req_cols]
    core_missing = np.isnan(X[:, core_idx]).any(axis=1) if core_idx else np.zeros(len(df), dtype=bool)
    invalid_row = (miss_frac > max_missing_fraction) | core_missing

    model_names: list[str] = bundle["model_names"]
    models: dict = bundle["models"]
    policy = bundle["conservative_policy"]
    min_agree = int(policy["min_agreement"])
    prob_hi = float(policy["prob_highway_min"])
    prob_lo = float(policy["prob_service_max"])

    prob_mat = np.column_stack([models[m].predict_proba(X)[:, 1] for m in model_names])
    prob_hw = prob_mat.mean(axis=1)
    prob_sr = 1.0 - prob_hw
    hw_votes = (prob_mat >= 0.5).sum(axis=1)
    agree_cnt = np.maximum(hw_votes, len(model_names) - hw_votes)

    preds, confs, reasons = [], [], []
    for i in range(len(df)):
        if invalid_row[i]:
            preds.append(UNC)
            confs.append("invalid_input")
            reasons.append(
                f"insufficient_valid_features(missing={int(miss_cnt[i])}/{n_feats},core_missing={bool(core_missing[i])})"
            )
            continue

        p_h = float(prob_hw[i])
        ag = int(agree_cnt[i])
        is_art, art_reason = is_urban_arterial_context(df.iloc[i], p_h, prob_hi)
        if is_art:
            preds.append(ART)
            confs.append("medium" if p_h < 0.55 else "low")
            reasons.append(art_reason)
        elif int(hw_votes[i]) >= min_agree and p_h >= prob_hi:
            preds.append(HW)
            confs.append("high" if (ag == len(model_names) and p_h >= 0.80) else "medium")
            reasons.append("conservative_ensemble_highway")
        elif int(len(model_names) - hw_votes[i]) >= min_agree and p_h <= prob_lo:
            preds.append(SR)
            confs.append("high" if (ag == len(model_names) and p_h <= 0.20) else "medium")
            reasons.append("conservative_ensemble_service_road")
        else:
            preds.append(UNC)
            confs.append("low")
            reasons.append(f"abstain(agree={ag}/{len(model_names)},prob_hw={p_h:.2f})")

    out_cols = {}
    for id_col in ("queue_id", "matched_osm_id", "corridor_zone_id", "trajectory_id"):
        if id_col in df.columns:
            out_cols[id_col] = df[id_col].values

    out_df = pd.DataFrame(out_cols)
    out_df["model_tier"] = bundle["tier"]
    out_df["model_name"] = bundle["name"]
    out_df["predicted_class"] = preds
    out_df["prob_highway"] = np.where(invalid_row, np.nan, np.round(prob_hw, 6))
    out_df["prob_service_road"] = np.where(invalid_row, np.nan, np.round(prob_sr, 6))
    out_df["model_agreement_count"] = np.where(invalid_row, 0, agree_cnt)
    out_df["confidence_level"] = confs
    out_df["missing_feature_count"] = miss_cnt.astype(int)
    out_df["abstention_reason"] = reasons
    out_df["label_provenance"] = "final_prototype_inference"
    return out_df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run reproducible Seattle GNSS road-class inference.")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--model-tier", choices=["primary", "secondary", "baseline"], default="primary")
    p.add_argument("--input-csv", type=Path, required=True)
    p.add_argument("--output-csv", type=Path, required=True)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main() -> int:
    args = parse_args()
    if not args.input_csv.is_file():
        raise FileNotFoundError(f"Input CSV not found: {args.input_csv}")
    if args.output_csv.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output_csv}")

    bundle, _ = load_verified_bundle(args.manifest, args.model_tier)
    df = pd.read_csv(args.input_csv)
    pred_df = predict_dataframe(df, bundle)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(args.output_csv, index=False)
    print(f"Predicted {len(pred_df)} rows using {bundle['name']} -> {args.output_csv}")
    print("Class counts:", pred_df["predicted_class"].value_counts().to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
