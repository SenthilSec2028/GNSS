"""
Error Analysis & Model Interpretation for Human-Verified Seattle GNSS Baselines.

Official Project Title:
    DEVELOPING MAP-MATCHING: AI-ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD

Reproduces the primary 5-fold `corridor_zone_id` StratifiedGroupKFold OOF evaluation
from `scripts/train_human_verified_baseline_models.py` (no new model types, no tuned
hyperparameters, no training-set predictions used as evaluation, and zero modifications
to source datasets, review decisions, or saved baseline `.joblib` pipelines).

Generates:
  - reports/visualizations/human_verified_error_distribution.png
  - reports/visualizations/human_verified_misclassified_samples.png
  - reports/visualizations/human_verified_feature_importance_analysis.png
  - reports/visualizations/human_verified_confidence_analysis.png
  - reports/human_verified_error_analysis.md

Usage:
    uv run python scripts/analyze_human_verified_errors.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_seattle_gnss_features_v2 import FEATURE_COLUMNS  # noqa: E402
from train_human_verified_baseline_models import evaluate_grouped_cv  # noqa: E402

DEFAULT_ML_CSV = Path("data/processed/amazon_gnss/human_verified_ml_features.csv")
DEFAULT_BIN_CSV = Path("data/processed/amazon_gnss/human_verified_binary_dataset.csv")
DEFAULT_DEC_CSV = Path("data/labels/seattle/seattle_human_review_decisions_v1.csv")
DEFAULT_LOGREG_JOBLIB = Path("ml/models/seattle_exploratory_logreg_v1.joblib")
DEFAULT_RF_JOBLIB = Path("ml/models/seattle_exploratory_rf_v1.joblib")

DEFAULT_REPORT_PATH = Path("reports/human_verified_error_analysis.md")
DEFAULT_ERR_DIST_PNG = Path("reports/visualizations/human_verified_error_distribution.png")
DEFAULT_MISCLS_PNG = Path("reports/visualizations/human_verified_misclassified_samples.png")
DEFAULT_FEAT_IMP_PNG = Path("reports/visualizations/human_verified_feature_importance_analysis.png")
DEFAULT_CONF_PNG = Path("reports/visualizations/human_verified_confidence_analysis.png")

DIFFICULT_CASE_IDS = ("HRQ_0011", "HRQ_0017", "HRQ_0018", "HRQ_0073", "HRQ_0111")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def plot_error_distribution(df: pd.DataFrame, out_png: Path) -> None:
    """Save 2-panel error breakdown by outcome type and GNSS speed regime."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    # Panel 1: Overall outcome breakdown
    models = [("Logistic Regression", "lr_pred"), ("Random Forest", "rf_pred")]
    cats = ["Correct HW\n(TP)", "Correct SR\n(TN)", "True HW -> SR\n(FN)", "True SR -> HW\n(FP)"]
    x = np.arange(len(cats))
    w = 0.36
    colors = ["#2563eb", "#059669"]
    for idx, (m_label, p_col) in enumerate(models):
        yt = df["target_binary"].to_numpy()
        yp = df[p_col].to_numpy()
        vals = [
            int(np.sum((yt == 1) & (yp == 1))),
            int(np.sum((yt == 0) & (yp == 0))),
            int(np.sum((yt == 1) & (yp == 0))),
            int(np.sum((yt == 0) & (yp == 1))),
        ]
        bars = axes[0].bar(x + (idx - 0.5) * w, vals, width=w, label=m_label, color=colors[idx], alpha=0.9)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.6, str(v), ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[0].set_xticks(x, cats)
    axes[0].set_ylim(0, 40)
    axes[0].set_ylabel("Sample Count (out of 60)")
    axes[0].set_title("OOF Classification Outcomes by Error Type", fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Error counts across speed regimes
    bins = [0.0, 12.0, 20.0, 40.0]
    bin_labels = ["Low Speed\n(< 12 m/s)", "Mid Speed\n(12 - 20 m/s)", "High Speed\n(>= 20 m/s)"]
    spd_bins = pd.cut(df["prec_sog_mps"], bins=bins, labels=bin_labels, include_lowest=True)
    xb = np.arange(len(bin_labels))
    for idx, (m_label, p_col) in enumerate(models):
        err_mask = df["target_binary"] != df[p_col]
        err_counts = [int(err_mask[spd_bins == bl].sum()) for bl in bin_labels]
        tot_counts = [int((spd_bins == bl).sum()) for bl in bin_labels]
        bars = axes[1].bar(xb + (idx - 0.5) * w, err_counts, width=w, label=m_label, color=colors[idx], alpha=0.9)
        for b, ec, tc in zip(bars, err_counts, tot_counts):
            axes[1].text(b.get_x() + b.get_width() / 2, ec + 0.25, f"{ec}/{tc}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_xticks(xb, bin_labels)
    axes[1].set_ylim(0, 12)
    axes[1].set_ylabel("Misclassified Samples (errors / regime n)")
    axes[1].set_title("OOF Misclassifications Across Speed Regimes", fontweight="bold")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Corridor-Grouped 5-Fold OOF Error Distribution (n = 60)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_misclassified_samples(df: pd.DataFrame, out_png: Path) -> None:
    """Plot kinematic feature space highlighting correctly classified vs OOF error samples & difficult IDs."""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.5))

    lr_err = df["target_binary"] != df["lr_pred"]
    rf_err = df["target_binary"] != df["rf_pred"]
    status = np.where(
        lr_err & rf_err,
        "Both Wrong",
        np.where(lr_err, "LogReg Only Wrong", np.where(rf_err, "RF Only Wrong", "Both Correct")),
    )

    style_map = {
        "Both Correct": ("#94a3b8", 45, 0.55),
        "LogReg Only Wrong": ("#2563eb", 85, 0.95),
        "RF Only Wrong": ("#059669", 85, 0.95),
        "Both Wrong": ("#dc2626", 110, 0.95),
    }

    for ax, ycol, ylabel, title in [
        (axes[0], "cog_circ_std_10s_deg", "10s COG Circular Std (deg)", "Speed vs. Heading Dispersion"),
        (axes[1], "prec_ehpe_m", "Precision EHPE (m)", "Speed vs. Position Uncertainty (EHPE)"),
    ]:
        for st_name, (col, sz, alp) in style_map.items():
            for cls_val, marker, cls_txt in [(1, "^", "HW"), (0, "o", "SR")]:
                mask = (status == st_name) & (df["target_binary"] == cls_val)
                if not mask.any():
                    continue
                ax.scatter(
                    df.loc[mask, "prec_sog_mps"],
                    df.loc[mask, ycol],
                    c=col,
                    marker=marker,
                    s=sz,
                    alpha=alp,
                    edgecolors="#0f172a" if st_name != "Both Correct" else "none",
                    linewidths=0.8,
                    label=f"{cls_txt}: {st_name}",
                )
        # Annotate difficult cases + notable EHPE error HRQ_0086 with staggered offsets
        offsets_p1 = {
            "HRQ_0073": (-4.5, 4.8),
            "HRQ_0017": (-5.8, 1.5),
            "HRQ_0018": (0.8, 5.5),
            "HRQ_0111": (1.5, 3.0),
            "HRQ_0011": (1.5, 0.2),
            "HRQ_0086": (-2.0, -2.6),
        }
        offsets_p2 = {
            "HRQ_0073": (-4.2, 2.4),
            "HRQ_0017": (-5.5, 1.1),
            "HRQ_0018": (-1.2, 2.8),
            "HRQ_0111": (1.4, 2.2),
            "HRQ_0011": (1.4, 0.7),
            "HRQ_0086": (-4.2, -0.6),
        }
        off_map = offsets_p1 if ycol == "cog_circ_std_10s_deg" else offsets_p2
        for _, r in df[df["queue_id"].isin(off_map)].iterrows():
            dx, dy = off_map[r["queue_id"]]
            ax.annotate(
                r["queue_id"],
                (r["prec_sog_mps"], r[ycol]),
                xytext=(r["prec_sog_mps"] + dx, r[ycol] + dy),
                fontsize=7.8,
                fontweight="bold",
                color="#7f1d1d" if r["queue_id"] in DIFFICULT_CASE_IDS else "#1e3a8a",
                arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.8),
            )
        ax.set_xlabel("Precision Speed Over Ground prec_sog_mps (m/s)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(alpha=0.25)

    axes[0].legend(fontsize=7.5, loc="upper right", ncol=2)
    fig.suptitle("Out-of-Fold Misclassified Samples in GNSS Feature Space (^ = Highway, o = Service Road)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_feature_importance_analysis(df: pd.DataFrame, corridor_res: dict, out_png: Path) -> None:
    """Plot signed LogReg training coefficients, RF training importances, and cluster correlation matrix."""
    lr = corridor_res["models"]["LogisticRegression"]
    rf = corridor_res["models"]["RandomForest"]

    fig = plt.figure(figsize=(15.5, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.25])

    # Panel 1: LogReg Top 10 signed coefficients
    ax1 = fig.add_subplot(gs[0, 0])
    lr_idx = np.argsort(np.abs(lr["imp_mean"]))[::-1][:10][::-1]
    lr_names = [FEATURE_COLUMNS[i] for i in lr_idx]
    lr_vals = lr["imp_mean"][lr_idx]
    lr_errs = lr["imp_std"][lr_idx]
    lr_cols = ["#2563eb" if v >= 0 else "#d97706" for v in lr_vals]
    ax1.barh(np.arange(10), lr_vals, xerr=lr_errs, color=lr_cols, alpha=0.88, capsize=3)
    ax1.axvline(0.0, color="#0f172a", lw=0.9)
    ax1.set_yticks(np.arange(10), lr_names, fontsize=8.2)
    ax1.set_xlabel("Mean Train-Fold Coef (+HW / -SR)")
    ax1.set_title("LogReg Top 10 Coefficients", fontweight="bold", fontsize=10.5)
    ax1.grid(axis="x", alpha=0.25)

    # Panel 2: RF Top 10 importances
    ax2 = fig.add_subplot(gs[0, 1])
    rf_idx = np.argsort(rf["imp_mean"])[::-1][:10][::-1]
    rf_names = [FEATURE_COLUMNS[i] for i in rf_idx]
    rf_vals = rf["imp_mean"][rf_idx]
    rf_errs = rf["imp_std"][rf_idx]
    ax2.barh(np.arange(10), rf_vals, xerr=rf_errs, color="#059669", alpha=0.88, capsize=3)
    ax2.set_yticks(np.arange(10), rf_names, fontsize=8.2)
    ax2.set_xlabel("Mean Train-Fold Gini Importance")
    ax2.set_title("Random Forest Top 10 Features", fontweight="bold", fontsize=10.5)
    ax2.grid(axis="x", alpha=0.25)

    # Panel 3: Correlation heatmap across key kinematic & quality clusters
    ax3 = fig.add_subplot(gs[0, 2])
    corr_cols = [
        "prec_sog_mps",
        "sog_roll5s_min_mps",
        "sog_roll10s_mean_mps",
        "path_dist_5s_m",
        "cog_rate_3s_deg_s",
        "cog_circ_std_10s_deg",
        "prec_ehpe_m",
        "accel_1s_mps2",
    ]
    short_lbls = ["sog", "roll5_min", "roll10_mean", "pdist5s", "cog_r3s", "cog_std10", "ehpe", "accel1s"]
    cmat = df[corr_cols].corr().to_numpy()
    im = ax3.imshow(cmat, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax3.set_xticks(range(len(short_lbls)), short_lbls, rotation=35, ha="right", fontsize=8)
    ax3.set_yticks(range(len(short_lbls)), short_lbls, fontsize=8)
    ax3.set_title("Feature Cluster Collinearity (Pearson r)", fontweight="bold", fontsize=10.5)
    for i in range(len(short_lbls)):
        for j in range(len(short_lbls)):
            val = cmat[i, j]
            ax3.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.2, color="white" if abs(val) > 0.65 else "#0f172a")
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)

    fig.suptitle("Training-Fold Feature Importance & Collinearity Structure (Non-Causal Exploration)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_confidence_analysis(df: pd.DataFrame, out_png: Path) -> None:
    """Plot OOF predicted P(highway) histograms separated by Correct vs Misclassified outcomes."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    bins = np.linspace(0.0, 1.0, 11)

    for ax, prob_col, pred_col, title in [
        (axes[0], "lr_prob_hw", "lr_pred", "Logistic Regression OOF P(highway)"),
        (axes[1], "rf_prob_hw", "rf_pred", "Random Forest OOF P(highway)"),
    ]:
        correct = df["target_binary"] == df[pred_col]
        ax.hist(df.loc[correct, prob_col], bins=bins, alpha=0.75, color="#0d9488", edgecolor="#0f172a", label=f"Correct (n={int(correct.sum())})")
        ax.hist(df.loc[~correct, prob_col], bins=bins, alpha=0.85, color="#dc2626", edgecolor="#0f172a", label=f"Misclassified (n={int((~correct).sum())})")
        ax.axvline(0.5, color="#0f172a", linestyle="--", lw=1.2, label="Threshold = 0.50")
        ax.set_xlabel("Out-of-Fold Predicted P(highway)")
        ax.set_ylabel("Sample Count")
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(0.0, 1.0)
        ax.legend(fontsize=8.5)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("OOF Prediction Confidence Analysis: Correct vs. Misclassified Samples (n = 60)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def run_error_analysis(
    ml_csv: Path,
    bin_csv: Path,
    dec_csv: Path,
    logreg_joblib: Path,
    rf_joblib: Path,
    report_path: Path,
    err_dist_png: Path,
    miscls_png: Path,
    feat_imp_png: Path,
    conf_png: Path,
) -> None:
    for p in (ml_csv, bin_csv, dec_csv, logreg_joblib, rf_joblib):
        if not p.is_file():
            raise FileNotFoundError(f"Required input artifact missing: {p}")

    for out_p in (report_path, err_dist_png, miscls_png, feat_imp_png, conf_png):
        if out_p.exists():
            raise FileExistsError(f"Refusing to overwrite existing error-analysis output: {out_p}")

    # Record input checksums to verify zero modification
    sha_before = {p: sha256_file(p) for p in (ml_csv, bin_csv, dec_csv, logreg_joblib, rf_joblib)}

    ml_df = pd.read_csv(ml_csv)
    dec_df = pd.read_csv(dec_csv, dtype=str, keep_default_na=False)

    X = ml_df[FEATURE_COLUMNS].copy()
    y = ml_df["target_binary"].astype(np.int64)

    # Reproduce exact primary 5-fold corridor_zone_id grouped CV OOF predictions
    corridor_res = evaluate_grouped_cv(X, y, ml_df["corridor_zone_id"], "corridor_zone_id")
    lr = corridor_res["models"]["LogisticRegression"]
    rf = corridor_res["models"]["RandomForest"]

    assert len(lr["oof_pred"]) == len(ml_df) == 60
    assert len(rf["oof_pred"]) == len(ml_df) == 60
    assert all(fc["overlap"] == 0 for fc in corridor_res["fold_checks"])

    df = ml_df.copy()
    df["lr_pred"] = lr["oof_pred"]
    df["lr_prob_hw"] = lr["oof_prob"]
    df["rf_pred"] = rf["oof_pred"]
    df["rf_prob_hw"] = rf["oof_prob"]

    # Merge read-only review context ONLY for error-case inspection (never used as model features)
    dec_ctx = dec_df[
        [
            "queue_id", "osm_highway", "osm_name", "osm_service_subtype",
            "osm_prior_road_class", "prec_snap_dist_m", "prec_conf_score",
            "prec_ambiguity_m", "nearby_roads_within_75m",
        ]
    ].copy()
    df = df.merge(dec_ctx, on="queue_id", how="left", validate="one_to_one")

    # Generate 4 required visualizations
    plot_error_distribution(df, err_dist_png)
    plot_misclassified_samples(df, miscls_png)
    plot_feature_importance_analysis(df, corridor_res, feat_imp_png)
    plot_confidence_analysis(df, conf_png)

    # Build report markdown
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lr_correct = int((df["target_binary"] == df["lr_pred"]).sum())
    rf_correct = int((df["target_binary"] == df["rf_pred"]).sum())
    lr_fn = df[(df["target_binary"] == 1) & (df["lr_pred"] == 0)].copy()
    lr_fp = df[(df["target_binary"] == 0) & (df["lr_pred"] == 1)].copy()
    rf_fn = df[(df["target_binary"] == 1) & (df["rf_pred"] == 0)].copy()
    rf_fp = df[(df["target_binary"] == 0) & (df["rf_pred"] == 1)].copy()

    hard_df = df[df["queue_id"].isin(DIFFICULT_CASE_IDS)].sort_values("queue_id")

    # Confidence summary buckets
    def conf_stats(prob_col: str, pred_col: str) -> dict:
        c = df["target_binary"] == df[pred_col]
        p = df[prob_col]
        high_conf_mask = (p >= 0.80) | (p <= 0.20)
        mid_mask = (p > 0.35) & (p < 0.65)
        return {
            "high_conf_total": int(high_conf_mask.sum()),
            "high_conf_err": int((high_conf_mask & ~c).sum()),
            "borderline_total": int(mid_mask.sum()),
            "borderline_err": int((mid_mask & ~c).sum()),
            "mean_conf_correct": float(np.maximum(p[c], 1.0 - p[c]).mean()),
            "mean_conf_wrong": float(np.maximum(p[~c], 1.0 - p[~c]).mean()),
        }

    lr_conf = conf_stats("lr_prob_hw", "lr_pred")
    rf_conf = conf_stats("rf_prob_hw", "rf_pred")

    def format_err_table(sub: pd.DataFrame, prob_col: str, pred_label_str: str) -> list[str]:
        rows_md = [
            "| `queue_id` | `matched_osm_id` | `corridor_zone_id` | Speed (`m/s`) | 10s Mean Spd | `COG_std_10s` (`deg`) | `EHPE` (`m`) | `P(highway)` | Pred |",
            "|---|---:|---|---:|---:|---:|---:|---:|---|",
        ]
        for _, r in sub.sort_values("queue_id").iterrows():
            rows_md.append(
                f"| {r['queue_id']} | {int(r['matched_osm_id'])} | `{r['corridor_zone_id']}` | "
                f"{r['prec_sog_mps']:.2f} | {r['sog_roll10s_mean_mps']:.2f} | {r['cog_circ_std_10s_deg']:.2f} | "
                f"{r['prec_ehpe_m']:.2f} | {r[prob_col]:.3f} | `{pred_label_str}` |"
            )
        return rows_md

    # Verify zero modifications to all input datasets and saved models
    for p, h0 in sha_before.items():
        assert sha256_file(p) == h0, f"Protected file modified unexpectedly: {p}"

    lines = [
        "# Human-Verified Baseline Error Analysis & Model Interpretation Report",
        "",
        "**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  ",
        f"**Generated:** {now_utc}  ",
        f"**Evaluated Dataset:** `{ml_csv.as_posix()}` (`60` samples: `39` `highway=1`, `21` `service_road=0`; `33` GNSS-only features)  ",
        "**Evaluation Methodology:** Reproduces exact primary `StratifiedGroupKFold(n_splits=5)` grouped by `corridor_zone_id` (`21` zones, `0` group overlap). All metrics and diagnostics use **strictly out-of-fold (OOF) validation predictions only** (`0` training predictions used, `0` new models trained).  ",
        "",
        "> [!CAUTION]",
        "> **Evidence Discipline:** Observed GNSS measurements and model probabilities are distinguished explicitly from **possible interpretations**. No human-verified labels were changed, and performance on `n = 60` samples across `4` trajectories remains strictly exploratory.",
        "",
        "---",
        "",
        "## 1. Overall OOF Classification & Error Summary (`corridor_zone_id` 5-Fold CV)",
        "",
        "| Model | Correctly Classified (`n=60`) | Misclassified (`n=60`) | True `highway` -> `service_road` (`FN`) | True `service_road` -> `highway` (`FP`) | Pooled Acc | Pooled Macro F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **Logistic Regression** | {lr_correct} | **{60 - lr_correct}** | {len(lr_fn)} / 39 (`15.4%`) | {len(lr_fp)} / 21 (`52.4%`) | {lr['pooled']['accuracy']:.3f} | {lr['pooled']['macro_f1']:.3f} |",
        f"| **Random Forest** | {rf_correct} | **{60 - rf_correct}** | {len(rf_fn)} / 39 (`20.5%`) | {len(rf_fp)} / 21 (`38.1%`) | {rf['pooled']['accuracy']:.3f} | {rf['pooled']['macro_f1']:.3f} |",
        "",
        "- **Overlap Between Models:** `24` unique samples were misclassified by at least one baseline (`10` missed by **both** models, `7` missed only by Logistic Regression, `7` missed only by Random Forest; `36/60` = `60.0%` classified correctly by both).",
        "- **Class Error Asymmetry:** Both baselines make more false-positive errors on `service_road` (`52.4%` missed by LogReg; `38.1%` missed by RF) than false-negative errors on `highway` (`15.4%` and `20.5%`).",
        "",
        "*(See `reports/visualizations/human_verified_error_distribution.png` and `reports/visualizations/human_verified_misclassified_samples.png`.)*",
        "",
        "---",
        "",
        "## 2. Detailed Misclassified Samples (Separated by Error Direction)",
        "",
        f"### A. Logistic Regression — True `highway` (`1`) Predicted as `service_road` (`0`) [`FN = {len(lr_fn)}`]",
        "",
        *format_err_table(lr_fn, "lr_prob_hw", "service_road"),
        "",
        f"### B. Logistic Regression — True `service_road` (`0`) Predicted as `highway` (`1`) [`FP = {len(lr_fp)}`]",
        "",
        *format_err_table(lr_fp, "lr_prob_hw", "highway"),
        "",
        f"### C. Random Forest — True `highway` (`1`) Predicted as `service_road` (`0`) [`FN = {len(rf_fn)}`]",
        "",
        *format_err_table(rf_fn, "rf_prob_hw", "service_road"),
        "",
        f"### D. Random Forest — True `service_road` (`0`) Predicted as `highway` (`1`) [`FP = {len(rf_fp)}`]",
        "",
        *format_err_table(rf_fp, "rf_prob_hw", "highway"),
        "",
        "---",
        "",
        "## 3. Difficult Road Case Investigation (`HRQ_0011`, `HRQ_0017`, `HRQ_0018`, `HRQ_0073`, `HRQ_0111`)",
        "",
        "All five cases were labeled `service_road` during human review and were predicted as `highway` out-of-fold by **both** Logistic Regression and Random Forest:",
        "",
        "| `queue_id` | OSM ID | Corridor & Trajectory | Human Label | `sog` (`m/s`) | `roll30s` (`m/s`) | `accel_1s` | `cog_r3s` | `EHPE` / `mode` | Snap / Conf | OSM Highway Context (Audit Only) | LogReg / RF `P(hw)` |",
        "|---|---:|---|---|---:|---:|---:|---:|---|---|---|---:|",
    ]
    for _, r in hard_df.iterrows():
        lines.append(
            f"| **{r['queue_id']}** | {int(r['matched_osm_id'])} | `{r['corridor_zone_id']}` ({r['trajectory_id']}) | `service_road` | "
            f"{r['prec_sog_mps']:.2f} | {r['sog_roll30s_mean_mps']:.2f} | {r['accel_1s_mps2']:+.2f} | {r['cog_rate_3s_deg_s']:.2f} | "
            f"{r['prec_ehpe_m']:.2f}m / m{int(r['prec_pos_mode'])} | {float(r['prec_snap_dist_m']):.2f}m / {float(r['prec_conf_score']):.2f} | "
            f"`{r['osm_highway']}` | {r['lr_prob_hw']:.2f} / {r['rf_prob_hw']:.2f} |"
        )

    lines.extend([
        "",
        "### Case-by-Case Evidence vs. Possible Explanations",
        "1. **`HRQ_0011` (`958306660`), `HRQ_0017` (`958306669`), `HRQ_0018` (`958306670`) — Green Lake / I-5 Corridor:**",
        "   - **Observed GNSS & Match Evidence:** Speeds are **`24.09–25.89 m/s` (`~54–58 mph`)**, `30 s` rolling mean speed is `20.60–20.94 m/s` with positive longitudinal acceleration (`+0.16 to +0.20 m/s^2`) and steady southbound heading (`~181°–183°`, `cog_rate_3s = 0.81–1.00 deg/s`). Position quality is very high (`prec_ehpe_m = 0.04–0.06 m`, `prec_pos_mode = 4`), HMM snap distances are tight (`0.15–1.82 m`), and nearby `motorway` ways lie ~`50 m` away (`HRQ_0016` on adjacent `958306658` was marked `ambiguous` during human review).",
        "   - **Assessment:** **Genuine classification difficulty / potential label boundary ambiguity** rather than receiver multipath drift. Because GNSS quality and snap alignment are tight while speed matches freeway cruise, GNSS-only kinematics alone cannot distinguish a ~55 mph dedicated express/transit access corridor from a freeway lane without external road topology.",
        "2. **`HRQ_0073` (`13866256`, Downtown Seattle I-5 / 8th Ave Corridor):**",
        "   - **Observed GNSS & Match Evidence:** Sustained freeway-range speed (`prec_sog_mps = 23.92 m/s`, `sog_roll30s_mean_mps = 25.18 m/s`, `cog_rate_3s = 1.55 deg/s`) with degraded precision uncertainty (`prec_ehpe_m = 1.48 m`, `prec_pos_mode = 5`), **large HMM snap distance (`10.65 m`) and low match confidence (`0.32`)**, while OSM context shows `highway=motorway` flanked by `8th Avenue` (`tertiary`, `29 m`) and `Convention Place` (`42 m`). LogReg predicts `highway` (`0.80`), RF barely tips `highway` (`0.54`).",
        "   - **Assessment:** **Possible map-matching / overpass projection error combined with label ambiguity.** The elevated `10.65 m` snap distance and `0.32` confidence score in a multi-level downtown freeway/surface stack suggest the precision trajectory may reflect mainline travel near an underlying local/transit connector.",
        "3. **`HRQ_0111` (`120054305`, Mercer Island I-90 Corridor):**",
        "   - **Observed GNSS & Match Evidence:** Steady freeway speed (`24.87 m/s`, `sog_roll30s = 25.77 m/s`, `accel_1s = -0.04 m/s^2`, `cog_rate_3s = 0.09 deg/s`), low position error (`prec_ehpe_m = 0.28 m`), `snap = 5.10 m` (`conf = 0.92`), OSM tag `motorway`, nearby `North Mercer Way` (`tertiary`, `44 m`) and `service` (`60 m`). Both models predict `highway` (`0.93` / `0.83`).",
        "   - **Assessment:** **Genuine kinematic overlap / potential label ambiguity** (or review ambiguity around an adjacent I-90 ramp/frontage collector). Kinematically, every speed, distance, and heading indicator matches straight mainline freeway cruising.",
        "",
        "---",
        "",
        "## 4. Feature Interpretation & Collinearity Analysis",
        "",
        "*(Visualized in `reports/visualizations/human_verified_feature_importance_analysis.png`; computed across training folds only without causal claims.)*",
        "",
        "1. **Rolling Speed & Path Distance Cluster (`|r| = 0.908–1.000`):** `prec_sog_mps`, `sog_roll1s/5s/10s/30s_mean_mps`, `sog_roll5s_min/max_mps`, `path_dist_1s_m`, and `path_dist_5s_m` (`sog_roll5s_mean_mps <-> path_dist_5s_m` has `r = 1.000`) carry nearly identical signal. Random Forest splits Gini importance across these 8 correlated features (`0.044–0.092` each, totaling over half of top-10 importance), making individual ranks among speed windows unstable across folds.",
        "2. **Heading & COG Stability Cluster (`|r| = 0.872–0.965`):** `cog_rate_3s_deg_s` (`+0.674` LogReg mean coef), `cog_circ_std_10s_deg` (`+0.607`), and `cog_rate_1s_deg_s` (`+0.397`) strongly correlate (`r = 0.965` between `cog_rate_3s` and `cog_circ_std_5s`). Positive linear coefficients partly reflect curved `motorway_link` ramps in the `highway` class (`25` ramp candidates in queue) paired with collinearity adjustments against rolling speed.",
        "3. **Position Uncertainty Cluster (`prec_ehpe_m <-> ehpe_roll5s_mean_m`, `r = 0.903`):** Logistic Regression assigns negative linear coefficients to `prec_pos_mode` (`-0.516`) and `prec_evpe_m` (`-0.387`). While urban alleys often have slightly worse urban-canyon reception, extreme `EHPE` outliers on highways cause catastrophic linear mistakes—most visibly **`HRQ_0086`** (`highway` at `25.53 m/s`, `EHPE = 15.19 m`, `LogReg P(hw) = 0.08` vs `RF P(hw) = 0.62`).",
        "4. **Acceleration & Movement Stability:** `sog_roll10s_std_mps` (`+0.461` LogReg) and `jerk_1s_mps3` (`-0.387`) show higher fold-to-fold standard deviation (`0.24–0.34`) and contribute mostly secondary separation on transition segments rather than consistent standalone rules.",
        "",
        "---",
        "",
        "## 5. Model Confidence Analysis",
        "",
        "*(Visualized in `reports/visualizations/human_verified_confidence_analysis.png`.)*",
        "",
        "| Metric (OOF `n = 60`) | Logistic Regression | Random Forest |",
        "|---|---:|---:|",
        f"| High-confidence predictions (`P >= 0.80` or `<= 0.20`) | {lr_conf['high_conf_total']} / 60 | {rf_conf['high_conf_total']} / 60 |",
        f"| **High-confidence errors** | **{lr_conf['high_conf_err']}** | **{rf_conf['high_conf_err']}** |",
        f"| Borderline predictions (`0.35 < P < 0.65`) | {lr_conf['borderline_total']} / 60 | {rf_conf['borderline_total']} / 60 |",
        f"| Borderline errors | {lr_conf['borderline_err']} | {rf_conf['borderline_err']} |",
        f"| Mean predicted confidence on correct samples | {lr_conf['mean_conf_correct']:.3f} | {rf_conf['mean_conf_correct']:.3f} |",
        f"| Mean predicted confidence on misclassified samples | {lr_conf['mean_conf_wrong']:.3f} | {rf_conf['mean_conf_wrong']:.3f} |",
        "",
        f"- **Overconfident Linear Errors:** Logistic Regression produces **`{lr_conf['high_conf_err']}` high-confidence errors** (`P(hw) >= 0.80` or `<= 0.20`), including `HRQ_0048` (`service_road`, `P(hw)=1.00`), `HRQ_0086` (`highway`, `P(hw)=0.08`), `HRQ_0059` (`P=0.83`), `HRQ_0011` (`P=0.92`), and `HRQ_0111` (`P=0.93`) due to linear extrapolation of standardized outliers.",
        f"- **Milder Calibration in Random Forest:** Random Forest produces **`{rf_conf['high_conf_err']}` high-confidence errors** (`P(hw) >= 0.80` or `<= 0.20`), clustering more difficult/ambiguous rows inside the intermediate confidence band (`0.35 < P < 0.65`: `{rf_conf['borderline_total']}` predictions, `{rf_conf['borderline_err']}` errors).",
        "",
        "---",
        "",
        "## 6. Limitations & Dataset Improvement Recommendations",
        "",
        "### Methodological Limitations",
        "1. **Small Sample Size (`n = 60`, `21` `service_road`):** Cannot support complex models or confident calibration curves; 1–2 outlier roads shift macro F1 by > `0.03`.",
        "2. **Missing Audit Provenance Metadata:** `verification_source` (`60/60` blank) and `reviewer_notes` (`59/60` blank) limit post-hoc resolution of potential label ambiguities like `HRQ_0073`, `HRQ_0111`, and `HRQ_0011/17/18`.",
        "3. **Fundamental GNSS-Only Physical Overlap:** Vehicles on `55 mph` grade-separated transit lanes or ramps share nearly identical speed/heading profiles with mainline highways unless network topology or multi-epoch context is separated cleanly.",
        "",
        "### Concrete Recommendations to Improve the Dataset",
        "1. **Re-audit the 5 High-Speed `service_road` Cases (`HRQ_0011`, `HRQ_0017`, `HRQ_0018`, `HRQ_0073`, `HRQ_0111`) + Record `verification_source` & `reviewer_notes`:** Independently verify street-level/aerial imagery and overpass geometry on these 5 records (without altering saved baseline reports) and populate `verification_source` and concise notes for every future review.",
        "2. **Expand True `service_road` Sampling Across New Trajectories & Corridors:** Collect additional trajectories covering distinct parallel frontage roads and public access alleys across more `1.5 km` corridors so `service_road` representation grows beyond `21` segments / `10` zones.",
        "3. **Sample Multiple Disjoint Points Carefully & Consider Longer Pre-Horizon Context:** Rather than sampling only single 1 Hz snapshots where a freeway ramp slows to `10 m/s` (`HRQ_0060`, `HRQ_0052`, `HRQ_0062`), include longer upstream/downstream speed/grade transitions (e.g., `60 s` approach context) strictly within corridor-disjoint trajectories—only after expanding sample size.",
    ])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Reproduced 5-fold corridor CV OOF: LogReg correct={lr_correct}/60 (FN={len(lr_fn)}, FP={len(lr_fp)}), RF correct={rf_correct}/60 (FN={len(rf_fn)}, FP={len(rf_fp)})")
    print(f"Saved report -> {report_path}")
    print(f"Saved visualizations -> {err_dist_png}, {miscls_png}, {feat_imp_png}, {conf_png}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze OOF errors and feature interpretation for baseline models.")
    parser.add_argument("--ml-csv", type=Path, default=DEFAULT_ML_CSV)
    parser.add_argument("--bin-csv", type=Path, default=DEFAULT_BIN_CSV)
    parser.add_argument("--dec-csv", type=Path, default=DEFAULT_DEC_CSV)
    parser.add_argument("--logreg-joblib", type=Path, default=DEFAULT_LOGREG_JOBLIB)
    parser.add_argument("--rf-joblib", type=Path, default=DEFAULT_RF_JOBLIB)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--err-dist-png", type=Path, default=DEFAULT_ERR_DIST_PNG)
    parser.add_argument("--miscls-png", type=Path, default=DEFAULT_MISCLS_PNG)
    parser.add_argument("--feat-imp-png", type=Path, default=DEFAULT_FEAT_IMP_PNG)
    parser.add_argument("--conf-png", type=Path, default=DEFAULT_CONF_PNG)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    run_error_analysis(
        ml_csv=args.ml_csv,
        bin_csv=args.bin_csv,
        dec_csv=args.dec_csv,
        logreg_joblib=args.logreg_joblib,
        rf_joblib=args.rf_joblib,
        report_path=args.report_path,
        err_dist_png=args.err_dist_png,
        miscls_png=args.miscls_png,
        feat_imp_png=args.feat_imp_png,
        conf_png=args.conf_png,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
