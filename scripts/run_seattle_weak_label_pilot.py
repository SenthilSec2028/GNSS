"""
Exploratory Seattle Highway-vs-Service-Road Weak-Label Classifier Pilot.

Uses automated visual imagery assessments (`auto_review_label`) from
`data/labels/seattle/amazon_gnss_manual_review_sample_v2_auto_review.csv`
as user-accepted weak labels (NOT human-verified ground truth).

Strict Isolation & Evaluation Rules:
  - Filters to `stream=precision` and joins 1:1 to
    `data/processed/amazon_gnss/amazon_gnss_features_v2.csv` on
    `(trajectory_id, gps_week, gps_tow_sec)`.
  - Uses ONLY the 33 GNSS-only `FEATURE_COLUMNS` defined in
    `scripts/build_seattle_gnss_features_v2.py`.
  - Excludes `ambiguous` rows from the binary pilot and reports their counts.
  - Uses `matched_osm_id` ONLY to form non-overlapping train/test groups
    (grouped holdout), never as a predictive feature.
  - Never uses OSM priors, matched-road attributes, coordinates, review strata,
    confidence scores, or other review metadata as features.
  - Checks grouped-split feasibility before training; refuses to train if both
    classes cannot appear in both train and test.
  - Fits preprocessing (median imputation + z-score scaling) strictly on train.

Outputs (new pilot files only; refuses to overwrite existing files):
  - data/processed/amazon_gnss/seattle_weak_label_pilot_dataset.csv
  - reports/seattle_weak_label_pilot_report.md

Usage:
    uv run python scripts/run_seattle_weak_label_pilot.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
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

DEFAULT_AUTO_REVIEW_CSV = Path("data/labels/seattle/amazon_gnss_manual_review_sample_v2_auto_review.csv")
DEFAULT_FEATURES_CSV = Path("data/processed/amazon_gnss/amazon_gnss_features_v2.csv")
DEFAULT_PILOT_DATASET_CSV = Path("data/processed/amazon_gnss/seattle_weak_label_pilot_dataset.csv")
DEFAULT_REPORT_PATH = Path("reports/seattle_weak_label_pilot_report.md")

JOIN_KEYS = ["trajectory_id", "gps_week", "gps_tow_sec"]
BINARY_CLASSES = ("highway", "service_road")
PILOT_SEED = 42
TEST_GROUP_FRAC = 0.30
L2_LAMBDA = 1.0


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    z_clip = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def fit_weighted_logistic_irls(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    l2_lambda: float = L2_LAMBDA,
    max_iter: int = 50,
    tol: float = 1e-8,
) -> tuple[np.ndarray, float, int]:
    """
    Fit balanced L2-regularized logistic regression strictly on training data via Newton-IRLS.
    Regularizes feature weights `w` only (never the intercept `b`).
    """
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1), dtype=np.float64)])
    theta = np.zeros(d + 1, dtype=np.float64)
    reg = np.eye(d + 1, dtype=np.float64) * l2_lambda
    reg[-1, -1] = 0.0  # Do not regularize bias term

    iters = 0
    for iters in range(1, max_iter + 1):
        p = sigmoid(Xb @ theta)
        grad = Xb.T @ (sample_weight * (p - y)) + reg @ theta
        w_hess = sample_weight * np.maximum(p * (1.0 - p), 1e-12)
        H = (Xb * w_hess[:, None]).T @ Xb + reg
        step = np.linalg.solve(H, grad)
        theta_next = theta - step
        if float(np.max(np.abs(step))) < tol:
            theta = theta_next
            break
        theta = theta_next

    return theta[:-1], float(theta[-1]), iters


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute binary confusion matrix and per-class precision, recall, F1, and macro metrics."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    def prf(pos_tp: int, pos_fp: int, pos_fn: int) -> dict[str, float]:
        prec = pos_tp / (pos_tp + pos_fp) if (pos_tp + pos_fp) > 0 else 0.0
        rec = pos_tp / (pos_tp + pos_fn) if (pos_tp + pos_fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {"precision": prec, "recall": rec, "f1": f1}

    hw = prf(tp, fp, fn)
    sr = prf(tn, fn, fp)
    acc = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
    bal_acc = 0.5 * (hw["recall"] + sr["recall"])
    macro_f1 = 0.5 * (hw["f1"] + sr["f1"])

    return {
        "tp_hw": tp,
        "tn_sr": tn,
        "fp_sr_as_hw": fp,
        "fn_hw_as_sr": fn,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "highway": hw,
        "service_road": sr,
    }


def make_stratified_group_holdout(
    df: pd.DataFrame,
    group_col: str,
    label_col: str,
    test_group_frac: float = TEST_GROUP_FRAC,
    seed: int = PILOT_SEED,
) -> tuple[bool, str, pd.Series]:
    """
    Assign rows to 'train' or 'test' grouped strictly by `group_col` (`matched_osm_id`),
    stratified per binary class so both train and test receive >= 1 group per class when feasible.
    """
    if df[group_col].isna().any():
        return False, "Missing `matched_osm_id` prevents grouped road splitting.", pd.Series(dtype=str)

    # Check if any road ID carries conflicting labels
    mixed = df.groupby(group_col)[label_col].nunique()
    if (mixed > 1).any():
        bad_g = mixed[mixed > 1].index.tolist()
        return (
            False,
            f"Road IDs {bad_g} contain multiple binary classes; pure class-stratified road grouping is blocked.",
            pd.Series(dtype=str),
        )

    rng = np.random.default_rng(seed)
    test_groups: set = set()
    for cls in BINARY_CLASSES:
        cls_groups = sorted(df.loc[df[label_col] == cls, group_col].unique().tolist())
        if len(cls_groups) < 2:
            return (
                False,
                f"Class `{cls}` has only {len(cls_groups)} distinct road group(s); at least 2 distinct "
                "`matched_osm_id` groups per class are required for a grouped train/test holdout.",
                pd.Series(dtype=str),
            )
        n_test = max(1, min(len(cls_groups) - 1, int(round(len(cls_groups) * test_group_frac))))
        chosen = rng.choice(cls_groups, size=n_test, replace=False)
        test_groups.update(chosen.tolist())

    split_series = np.where(df[group_col].isin(test_groups), "test", "train")
    tr_classes = set(df.loc[split_series == "train", label_col].unique())
    te_classes = set(df.loc[split_series == "test", label_col].unique())
    if tr_classes != set(BINARY_CLASSES) or te_classes != set(BINARY_CLASSES):
        return (
            False,
            f"Grouped split failed to retain both classes (train={tr_classes}, test={te_classes}).",
            pd.Series(dtype=str),
        )

    return True, "Feasible", pd.Series(split_series, index=df.index)


def run_pilot(
    auto_review_csv: Path,
    features_csv: Path,
    output_csv: Path,
    report_path: Path,
) -> None:
    if output_csv.exists():
        raise FileExistsError(f"Refusing to overwrite existing pilot dataset: {output_csv}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing pilot report: {report_path}")

    # Validate zero leakage in FEATURE_COLUMNS
    for col in FEATURE_COLUMNS:
        low = col.lower()
        for tok in FORBIDDEN_NAME_TOKENS:
            if tok in low:
                raise AssertionError(f"Forbidden token '{tok}' found in feature column '{col}'")

    ar_df = pd.read_csv(auto_review_csv, low_memory=False)
    prec_df = ar_df[ar_df["stream"] == "precision"].copy()
    prec_counts = prec_df["auto_review_label"].value_counts().to_dict()

    binary_raw = prec_df[prec_df["auto_review_label"].isin(BINARY_CLASSES)].copy()
    binary_raw = binary_raw[["review_id", *JOIN_KEYS, "stream", "matched_osm_id", "auto_review_label"]].copy()

    # Exact 1:1 join to unlabeled v2 GNSS features
    feature_use_cols = IDENTIFIER_COLUMNS + FEATURE_COLUMNS
    feat_df = pd.read_csv(features_csv, usecols=feature_use_cols, low_memory=False)
    joined = binary_raw.merge(
        feat_df,
        on=JOIN_KEYS,
        how="left",
        indicator=True,
        validate="one_to_one",
    )
    if (joined["_merge"] != "both").any():
        raise RuntimeError("Unmatched keys found when joining precision auto-review rows to v2 features.")
    joined = joined.drop(columns=["_merge"]).sort_values(JOIN_KEYS).reset_index(drop=True)

    # Report available usable binary examples and distinct road IDs BEFORE fitting
    hw_rows = int((joined["auto_review_label"] == "highway").sum())
    sr_rows = int((joined["auto_review_label"] == "service_road").sum())
    hw_roads = int(joined.loc[joined["auto_review_label"] == "highway", "matched_osm_id"].nunique())
    sr_roads = int(joined.loc[joined["auto_review_label"] == "service_road", "matched_osm_id"].nunique())
    print(
        f"Usable stream=precision weak-label examples: {len(joined)} "
        f"(highway={hw_rows} across {hw_roads} distinct matched_osm_id; "
        f"service_road={sr_rows} across {sr_roads} distinct matched_osm_id; "
        f"excluded ambiguous={prec_counts.get('ambiguous', 0)})."
    )

    feasible, reason, split_series = make_stratified_group_holdout(
        joined, group_col="matched_osm_id", label_col="auto_review_label"
    )
    if not feasible:
        raise RuntimeError(f"Grouped split infeasible — training aborted: {reason}")

    joined["split"] = split_series
    joined["group_matched_osm_id"] = joined["matched_osm_id"].astype(np.int64)
    joined["weak_label_provenance"] = "automated_visual_assessment_not_ground_truth"
    joined["target_highway"] = (joined["auto_review_label"] == "highway").astype(np.int64)

    train_df = joined[joined["split"] == "train"].reset_index(drop=True)
    test_df = joined[joined["split"] == "test"].reset_index(drop=True)

    # Assert zero road-ID overlap between train and test
    train_groups = set(train_df["group_matched_osm_id"].tolist())
    test_groups = set(test_df["group_matched_osm_id"].tolist())
    assert train_groups.isdisjoint(test_groups), "Road-group leakage detected between train and test!"

    X_train_raw = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    X_test_raw = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_train = train_df["target_highway"].to_numpy(dtype=np.int64)
    y_test = test_df["target_highway"].to_numpy(dtype=np.int64)

    # Train-only median imputation and standardization (no test statistics used)
    col_medians = np.zeros(X_train_raw.shape[1], dtype=np.float64)
    for j in range(X_train_raw.shape[1]):
        valid_vals = X_train_raw[:, j][~np.isnan(X_train_raw[:, j])]
        col_medians[j] = float(np.median(valid_vals)) if len(valid_vals) > 0 else 0.0

    X_train_imp = np.where(np.isnan(X_train_raw), col_medians[None, :], X_train_raw)
    X_test_imp = np.where(np.isnan(X_test_raw), col_medians[None, :], X_test_raw)

    col_means = X_train_imp.mean(axis=0)
    col_stds = X_train_imp.std(axis=0)
    col_stds = np.where(col_stds > 1e-12, col_stds, 1.0)

    X_train_std = (X_train_imp - col_means) / col_stds
    X_test_std = (X_test_imp - col_means) / col_stds

    # Balanced class weights on training set only
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    w_pos = len(y_train) / (2.0 * n_pos)
    w_neg = len(y_train) / (2.0 * n_neg)
    train_weights = np.where(y_train == 1, w_pos, w_neg)

    weights, bias, n_iters = fit_weighted_logistic_irls(X_train_std, y_train.astype(np.float64), train_weights)

    train_probs = sigmoid(X_train_std @ weights + bias)
    test_probs = sigmoid(X_test_std @ weights + bias)
    train_pred = (train_probs >= 0.5).astype(np.int64)
    test_pred = (test_probs >= 0.5).astype(np.int64)

    train_metrics = compute_binary_metrics(y_train, train_pred)
    test_metrics = compute_binary_metrics(y_test, test_pred)

    # Save pilot dataset (strictly keeping identifiers/groups/targets separate from FEATURE_COLUMNS)
    pilot_meta_cols = [
        "review_id",
        "trajectory_id",
        "gps_week",
        "gps_tow_sec",
        "epoch_idx_in_traj",
        "is_1hz_anchor",
        "stream",
        "group_matched_osm_id",
        "split",
        "weak_label_provenance",
    ]
    pilot_target_cols = ["auto_review_label", "target_highway"]
    pilot_out = joined[pilot_meta_cols + pilot_target_cols + FEATURE_COLUMNS].copy()

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pilot_out.to_csv(output_csv, index=False)

    tr_hw_g = int(train_df.loc[train_df["auto_review_label"] == "highway", "group_matched_osm_id"].nunique())
    tr_sr_g = int(train_df.loc[train_df["auto_review_label"] == "service_road", "group_matched_osm_id"].nunique())
    te_hw_g = int(test_df.loc[test_df["auto_review_label"] == "highway", "group_matched_osm_id"].nunique())
    te_sr_g = int(test_df.loc[test_df["auto_review_label"] == "service_road", "group_matched_osm_id"].nunique())

    # Top magnitude coefficients for exploratory interpretability
    coef_order = np.argsort(np.abs(weights))[::-1][:8]
    top_coefs = [(FEATURE_COLUMNS[idx], float(weights[idx])) for idx in coef_order]

    # Per-row held-out predictions table (weak-label exploratory inspection)
    test_eval_df = test_df[["review_id", "trajectory_id", "gps_tow_sec", "group_matched_osm_id", "auto_review_label"]].copy()
    test_eval_df["pred_prob_highway"] = np.round(test_probs, 4)
    test_eval_df["pred_label"] = np.where(test_pred == 1, "highway", "service_road")
    test_eval_df["matches_weak_label"] = test_eval_df["pred_label"] == test_eval_df["auto_review_label"]

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# Exploratory Weak-Label Seattle Classifier Pilot Report",
        "",
        f"**Generated:** {now_utc}  ",
        "**Model Status:** **EXPLORATORY & WEAK-LABEL-TRAINED ONLY**  ",
        f"**Weak-Label Source:** `{auto_review_csv.as_posix()}` (`auto_review_label` on `stream=precision`)  ",
        f"**Feature Source:** `{features_csv.as_posix()}` (`33` GNSS-only features from `build_seattle_gnss_features_v2.py`)  ",
        f"**Pilot Dataset CSV:** `{output_csv.as_posix()}` (`{len(pilot_out)}` rows × `{len(pilot_out.columns)}` cols)  ",
        "",
        "> [!WARNING]",
        "> **Do NOT treat these metrics as validated performance or ground-truth accuracy.** This exploratory pilot uses user-accepted automated visual assessments (`auto_review_label`) on a tiny `31`-row stratified subset (`29` road IDs; only `6` `service_road` rows across `4` road IDs). Human manual review (`human_review_label`) is still required for validated training and evaluation.",
        "",
        "---",
        "",
        "## 1. Available Weak-Label Sample & Join Summary (`stream=precision`)",
        "",
        "| Metric | Count | Distinct `matched_osm_id` | Notes |",
        "|---|---:|---:|---|",
        f"| Total rows in auto-review CSV | {len(ar_df):,} | — | Mixed `reference` (`{int((ar_df['stream'] != 'precision').sum())}`) + `precision` (`{len(prec_df)}`) |",
        f"| `stream=precision` rows | {len(prec_df):,} | — | Filtered strictly to precision stream |",
        f"| Excluded `ambiguous` (`precision`) | {prec_counts.get('ambiguous', 0):,} | — | Excluded from binary pilot |",
        f"| **Usable `highway` (`precision`)** | **{hw_rows:,}** | **{hw_roads:,}** | `100%` exact join (`is_1hz_anchor=True`: `{int(joined.loc[joined['auto_review_label']=='highway','is_1hz_anchor'].sum())}`) |",
        f"| **Usable `service_road` (`precision`)** | **{sr_rows:,}** | **{sr_roads:,}** | `100%` exact join (`is_1hz_anchor=True`: `{int(joined.loc[joined['auto_review_label']=='service_road','is_1hz_anchor'].sum())}`) |",
        f"| **Total binary pilot rows** | **{len(joined):,}** | **{hw_roads + sr_roads:,}** | `0` unmatched keys, `0` road IDs shared across classes |",
        "",
        "---",
        "",
        "## 2. Grouped Holdout Split & Feature/Preprocessing Isolation",
        "",
        f"- **Split Method:** Deterministic class-stratified grouped holdout by `matched_osm_id` (`seed={PILOT_SEED}`, `test_group_frac={TEST_GROUP_FRAC:.2f}`, minimum `1` distinct road ID per class in train and test).",
        f"- **Group Isolation Check:** Train distinct road IDs = `{len(train_groups)}` (`{tr_hw_g}` highway, `{tr_sr_g}` service_road); Test distinct road IDs = `{len(test_groups)}` (`{te_hw_g}` highway, `{te_sr_g}` service_road); intersection = **`{len(train_groups & test_groups)}`**.",
        f"- **Train Rows:** `{len(train_df)}` (`highway={n_pos}`, `service_road={n_neg}`).",
        f"- **Held-Out Test Rows:** `{len(test_df)}` (`highway={int((y_test==1).sum())}`, `service_road={int((y_test==0).sum())}`).",
        "- **Predictive `X` Columns:** Strictly the `33` `FEATURE_COLUMNS` from `build_seattle_gnss_features_v2.py`. `matched_osm_id`, coordinates, OSM priors, matched tags, review confidence, strata, and metadata were excluded from `X`.",
        f"- **Baseline Estimator:** Train-only median imputation + train-only z-score standardization + class-balanced L2-regularized Logistic Regression (`lambda={L2_LAMBDA}`, Newton-IRLS converged in `{n_iters}` iterations, `threshold=0.50`).",
        "",
        "---",
        "",
        "## 3. Held-Out Weak-Label Evaluation (Exploratory Only)",
        "",
        "### Confusion Matrix (Held-Out Road IDs, `n = " + str(len(test_df)) + "`)",
        "",
        "| Actual Weak Label \\ Predicted | Pred `service_road` (`0`) | Pred `highway` (`1`) | Support |",
        "|---|---:|---:|---:|",
        f"| **Actual `service_road` (`0`)** | {test_metrics['tn_sr']} | {test_metrics['fp_sr_as_hw']} | {int((y_test == 0).sum())} |",
        f"| **Actual `highway` (`1`)** | {test_metrics['fn_hw_as_sr']} | {test_metrics['tp_hw']} | {int((y_test == 1).sum())} |",
        "",
        "### Held-Out Metrics Against Weak Labels",
        "",
        "| Class / Aggregate | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
        f"| `highway` (`1`) | {test_metrics['highway']['precision']:.3f} | {test_metrics['highway']['recall']:.3f} | {test_metrics['highway']['f1']:.3f} | {int((y_test == 1).sum())} |",
        f"| `service_road` (`0`) | {test_metrics['service_road']['precision']:.3f} | {test_metrics['service_road']['recall']:.3f} | {test_metrics['service_road']['f1']:.3f} | {int((y_test == 0).sum())} |",
        f"| **Macro Average** | {0.5 * (test_metrics['highway']['precision'] + test_metrics['service_road']['precision']):.3f} | {test_metrics['balanced_accuracy']:.3f} | **{test_metrics['macro_f1']:.3f}** | {len(test_df)} |",
        f"| Accuracy | — | — | {test_metrics['accuracy']:.3f} | {len(test_df)} |",
        "",
        f"*(Training-set apparent reference — not for generalization claims: accuracy `{train_metrics['accuracy']:.3f}`, macro F1 `{train_metrics['macro_f1']:.3f}`, `highway` F1 `{train_metrics['highway']['f1']:.3f}`, `service_road` F1 `{train_metrics['service_road']['f1']:.3f}`.)*",
        "",
        "### Held-Out Test Rows Detail",
        "",
        "| `review_id` | `trajectory_id` | `gps_tow_sec` | `matched_osm_id` (group only) | Weak Label | P(highway) | Pred Label | Match Weak Label |",
        "|---|---|---:|---:|---|---:|---|---|",
    ]
    for _, row in test_eval_df.iterrows():
        lines.append(
            f"| {row['review_id']} | {row['trajectory_id']} | {row['gps_tow_sec']:.1f} | {int(row['group_matched_osm_id'])} | "
            f"{row['auto_review_label']} | {row['pred_prob_highway']:.4f} | {row['pred_label']} | {bool(row['matches_weak_label'])} |"
        )

    lines.extend([
        "",
        "### Largest Standardized Logistic Coefficients (Exploratory Inspection Only)",
        "",
        "| Feature | Standardized Weight (+ favors `highway`) |",
        "|---|---:|",
    ])
    for fname, coef in top_coefs:
        lines.append(f"| `{fname}` | {coef:+.4f} |")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Key Limitations",
        "",
        "1. **Weak Labels, Not Verified Ground Truth:** Labels come from `auto_review_label` (automated overhead imagery assessments), not human verification (`human_review_label`). Several rows in the manual-review package overlap or lie near ramp/frontage boundaries.",
        f"2. **Extreme Sample-Size Bottleneck (`service_road` = `{sr_roads}` road IDs):** Held-out evaluation on `service_road` rests on **`{te_sr_g}` held-out `matched_osm_id`** (`{int((y_test==0).sum())}` row(s)), so held-out `service_road` precision/recall/F1 is heavily quantized and cannot establish statistical confidence.",
        "3. **Stratified Sample Bias:** The 200-row sample intentionally oversamples edge cases (`highway_nominal`, `service_road_nominal`, `low_conf_or_high_snap`, `ref_prec_disagreement`), not real-world Seattle class priors.",
        "4. **Unverified Multi-Epoch / Cross-Trajectory Generalization:** All `31` usable precision rows happen to fall on `is_1hz_anchor=True` and come from only `4` drive trajectories (`trajectory_01`–`04`). A single road-grouped holdout still allows points from the same trajectory (at distant timestamps) in train and test; full validation requires trajectory/corridor-disjoint human-verified datasets with substantially more distinct `service_road` segments.",
    ])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved pilot dataset -> {output_csv}")
    print(f"Saved pilot report -> {report_path}")
    print(
        f"Held-out weak-label metrics (n={len(test_df)}): "
        f"acc={test_metrics['accuracy']:.3f}, macro_f1={test_metrics['macro_f1']:.3f}, "
        f"hw_f1={test_metrics['highway']['f1']:.3f}, sr_f1={test_metrics['service_road']['f1']:.3f}"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run exploratory Seattle weak-label classifier pilot.")
    parser.add_argument("--auto-review-csv", type=Path, default=DEFAULT_AUTO_REVIEW_CSV)
    parser.add_argument("--features-csv", type=Path, default=DEFAULT_FEATURES_CSV)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_PILOT_DATASET_CSV)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    run_pilot(args.auto_review_csv, args.features_csv, args.output_csv, args.report_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
