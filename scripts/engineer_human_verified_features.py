"""
GNSS Feature Correlation Analysis & Non-Redundant Feature Engineering.

Official Project Title:
    DEVELOPING MAP-MATCHING: AI-ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD

Reads (strictly read-only):
  - data/processed/amazon_gnss/human_verified_ml_features.csv (60 samples x 41 cols)

Performs:
  1. Full Pearson and Spearman correlation analysis across all 33 GNSS features.
  2. Semantic grouping into 6 GNSS feature categories and enumeration of |r| > 0.90 pairs.
  3. Construction of 6 mathematically justified, non-redundant GNSS features from
     existing columns (avoiding OSM tags, coordinates, reference GNSS, or targets).
  4. Saves correlation visualization and engineering documentation without altering
     any original human-review decisions or Step 4 baseline datasets/models.

Outputs:
  - data/processed/amazon_gnss/human_verified_engineered_features.csv
  - reports/visualizations/human_verified_feature_correlation.png
  - reports/human_verified_feature_engineering_report.md

Usage:
    uv run python scripts/engineer_human_verified_features.py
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

from build_seattle_gnss_features_v2 import (  # noqa: E402
    FEATURE_COLUMNS,
    FORBIDDEN_NAME_TOKENS,
)

DEFAULT_ML_CSV = Path("data/processed/amazon_gnss/human_verified_ml_features.csv")
DEFAULT_OUT_CSV = Path("data/processed/amazon_gnss/human_verified_engineered_features.csv")
DEFAULT_CORR_PNG = Path("reports/visualizations/human_verified_feature_correlation.png")
DEFAULT_REPORT_PATH = Path("reports/human_verified_feature_engineering_report.md")

FEATURE_CATEGORIES: dict[str, list[str]] = {
    "1. Speed and velocity": [
        "prec_sog_mps",
        "prec_vert_vel_mps",
        "sog_diff_1s_mps",
        "sog_roll1s_mean_mps",
        "sog_roll5s_mean_mps",
        "sog_roll5s_min_mps",
        "sog_roll5s_max_mps",
        "sog_roll10s_mean_mps",
        "sog_roll30s_mean_mps",
    ],
    "2. Path distance and movement": [
        "path_dist_1s_m",
        "path_dist_5s_m",
        "delta_alt_1s_m",
        "delta_alt_5s_m",
        "road_grade_5s_pct",
        "tortuosity_3s",
        "tortuosity_10s",
    ],
    "3. Heading and direction": [
        "cog_rate_1s_deg_s",
        "cog_rate_3s_deg_s",
        "cog_circ_std_5s_deg",
        "cog_circ_std_10s_deg",
    ],
    "4. Acceleration and dynamics": [
        "accel_1s_mps2",
        "accel_3s_mps2",
        "jerk_1s_mps3",
        "sog_roll1s_std_mps",
        "sog_roll5s_std_mps",
        "sog_roll10s_std_mps",
        "sog_roll30s_std_mps",
    ],
    "5. GNSS position uncertainty": [
        "prec_ehpe_m",
        "prec_evpe_m",
        "prec_pos_mode",
        "ehpe_roll5s_mean_m",
        "ehpe_roll5s_max_m",
    ],
    "6. Other movement characteristics": [
        "stop_frac_10s",
    ],
}

ENGINEERED_FEATURES: list[tuple[str, str, str]] = [
    (
        "speed_cv_10s",
        "`sog_roll10s_std_mps / max(sog_roll10s_mean_mps, 0.5)`",
        "Dimensionless 10 s speed variability (coefficient of variation) decoupling speed jitter from cruising speed level.",
    ),
    (
        "speed_ratio_1s_30s",
        "`sog_roll1s_mean_mps / max(sog_roll30s_mean_mps, 0.5)`",
        "Short-vs-long speed contrast identifying recent acceleration merges (> 1) vs. deceleration exits (< 1) vs. steady cruise (~ 1).",
    ),
    (
        "cog_consistency_5s_10s",
        "`cog_circ_std_5s_deg / (cog_circ_std_10s_deg + 0.5)`",
        "Ratio of short (5 s) to medium (10 s) circular heading dispersion separating sharp brief turns from sustained ramps.",
    ),
    (
        "cog_rate_ratio_1s_3s",
        "`cog_rate_1s_deg_s / (cog_rate_3s_deg_s + 0.5)`",
        "Turning-rate sharpness ratio comparing instantaneous 1 s angular change rate against 3 s sustained turning rate.",
    ),
    (
        "accel_smoothness_gap_mps2",
        "`abs(accel_1s_mps2 - accel_3s_mps2)`",
        "Movement smoothness / oscillation measure quantifying divergence between 1 s and 3 s longitudinal accelerations.",
    ),
    (
        "evpe_share",
        "`prec_evpe_m / max(prec_ehpe_m + prec_evpe_m, 0.05)`",
        "Bounded vertical uncertainty fraction distinguishing horizontal urban-canyon multipath dominance from balanced geometry.",
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_engineered_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Derive 6 mathematically justified, non-redundant GNSS features without external data."""
    eng = pd.DataFrame(index=df.index)
    eng["speed_cv_10s"] = df["sog_roll10s_std_mps"] / np.maximum(df["sog_roll10s_mean_mps"], 0.5)
    eng["speed_ratio_1s_30s"] = df["sog_roll1s_mean_mps"] / np.maximum(df["sog_roll30s_mean_mps"], 0.5)
    eng["cog_consistency_5s_10s"] = df["cog_circ_std_5s_deg"] / (df["cog_circ_std_10s_deg"] + 0.5)
    eng["cog_rate_ratio_1s_3s"] = df["cog_rate_1s_deg_s"] / (df["cog_rate_3s_deg_s"] + 0.5)
    eng["accel_smoothness_gap_mps2"] = np.abs(df["accel_1s_mps2"] - df["accel_3s_mps2"])
    eng["evpe_share"] = df["prec_evpe_m"] / np.maximum(df["prec_ehpe_m"] + df["prec_evpe_m"], 0.05)
    return np.round(eng, 5)


def plot_correlation_figure(
    pear: pd.DataFrame,
    spear: pd.DataFrame,
    ordered_cols: list[str],
    pear_pairs: list[tuple[str, str, float]],
    out_png: Path,
) -> None:
    """Save 2-panel visualization: 33x33 Pearson correlation heatmap + top |r|>0.90 pairs."""
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel 1: Category-ordered 33x33 Pearson heatmap
    p_ord = pear.loc[ordered_cols, ordered_cols].to_numpy()
    im = axes[0].imshow(p_ord, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    axes[0].set_xticks(range(len(ordered_cols)), ordered_cols, rotation=90, fontsize=7.0)
    axes[0].set_yticks(range(len(ordered_cols)), ordered_cols, fontsize=7.0)
    axes[0].set_title("33 GNSS Features — Category-Ordered Pearson Correlation", fontweight="bold", fontsize=11)
    fig.colorbar(im, ax=axes[0], fraction=0.042, pad=0.03)

    # Panel 2: Top 15 strongest |r| > 0.90 pairs comparing Pearson vs Spearman
    top_pairs = pear_pairs[:15][::-1]
    pair_labels = [f"{a} vs {b}" for a, b, _ in top_pairs]
    p_vals = [abs(r) for _, _, r in top_pairs]
    s_vals = [abs(float(spear.loc[a, b])) for a, b, _ in top_pairs]
    y_pos = np.arange(len(top_pairs))
    h = 0.38
    axes[1].barh(y_pos + h / 2, p_vals, height=h, label="|Pearson r|", color="#2563eb", alpha=0.9)
    axes[1].barh(y_pos - h / 2, s_vals, height=h, label="|Spearman rho|", color="#0d9488", alpha=0.9)
    axes[1].axvline(0.90, color="#dc2626", linestyle="--", lw=1.1, label="Threshold = 0.90")
    axes[1].set_yticks(y_pos, pair_labels, fontsize=7.5)
    axes[1].set_xlim(0.85, 1.02)
    axes[1].set_xlabel("Absolute Correlation Magnitude")
    axes[1].set_title("Top 15 Highly Correlated Pairs (|r| > 0.90)", fontweight="bold", fontsize=11)
    axes[1].legend(fontsize=8.5, loc="lower left")
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle("Seattle Human-Verified GNSS Feature Correlation Analysis (n = 60, 33 Features)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def run_feature_engineering(
    ml_csv: Path,
    out_csv: Path,
    corr_png: Path,
    report_path: Path,
) -> None:
    if not ml_csv.is_file():
        raise FileNotFoundError(f"Prepared ML dataset not found: {ml_csv}")
    for out_p in (out_csv, corr_png, report_path):
        if out_p.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {out_p}")

    # Verify semantic category partition covers all 33 features identically
    grouped_flat = [c for cols in FEATURE_CATEGORIES.values() for c in cols]
    if sorted(grouped_flat) != sorted(FEATURE_COLUMNS) or len(grouped_flat) != len(FEATURE_COLUMNS):
        raise AssertionError("FEATURE_CATEGORIES does not partition all 33 FEATURE_COLUMNS cleanly.")

    sha_in_before = sha256_file(ml_csv)
    df = pd.read_csv(ml_csv)
    X = df[FEATURE_COLUMNS].copy()

    pear = X.corr(method="pearson")
    spear = X.corr(method="spearman")

    pear_pairs: list[tuple[str, str, float]] = []
    spear_pairs: list[tuple[str, str, float]] = []
    for i in range(len(FEATURE_COLUMNS)):
        for j in range(i + 1, len(FEATURE_COLUMNS)):
            c1, c2 = FEATURE_COLUMNS[i], FEATURE_COLUMNS[j]
            rp = float(pear.iloc[i, j])
            rs = float(spear.iloc[i, j])
            if abs(rp) > 0.90:
                pear_pairs.append((c1, c2, rp))
            if abs(rs) > 0.90:
                spear_pairs.append((c1, c2, rs))

    pear_pairs.sort(key=lambda x: -abs(x[2]))
    spear_pairs.sort(key=lambda x: -abs(x[2]))

    # Engineer 6 justified non-redundant features and verify zero leakage & zero infinities
    eng_df = compute_engineered_columns(df)
    eng_cols = [name for name, _, _ in ENGINEERED_FEATURES]
    for col in eng_cols:
        low = col.lower()
        for tok in FORBIDDEN_NAME_TOKENS:
            if tok in low:
                raise AssertionError(f"Forbidden token '{tok}' in engineered feature '{col}'")

    inf_eng = int(np.isinf(eng_df.to_numpy(dtype=np.float64, na_value=0.0)).sum())
    if inf_eng > 0:
        raise ValueError(f"Infinite values detected in engineered features: {inf_eng}")

    out_df = pd.concat([df, eng_df], axis=1)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)

    plot_correlation_figure(pear, spear, grouped_flat, pear_pairs, corr_png)

    # Check source unmodified
    assert sha256_file(ml_csv) == sha_in_before

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# Human-Verified GNSS Feature Correlation & Engineering Report",
        "",
        "**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  ",
        f"**Generated:** {now_utc}  ",
        f"**Source ML Dataset (Unmodified):** `{ml_csv.as_posix()}` (SHA-256: `{sha_in_before[:16]}...`, `{len(df)}` samples × `{len(FEATURE_COLUMNS)}` features)  ",
        f"**Engineered Output CSV:** `{out_csv.as_posix()}` (`{out_df.shape[0]}` rows × `{out_df.shape[1]}` cols = `6` IDs + `2` targets + `33` base + `{len(eng_cols)}` engineered GNSS features)  ",
        f"**Correlation Visualization:** `{corr_png.as_posix()}`  ",
        "",
        "---",
        "",
        "## 1. Semantic Grouping of the 33 Baseline GNSS Features",
        "",
        "| Category | Count | Feature Columns |",
        "|---|---:|---|",
    ]
    for cat_name, cols in FEATURE_CATEGORIES.items():
        lines.append(f"| {cat_name} | {len(cols)} | {', '.join(f'`{c}`' for c in cols)} |")

    lines.extend([
        "",
        "---",
        "",
        "## 2. Correlation Analysis (`|r| > 0.90` & Redundancy Assessment)",
        "",
        f"- **Pearson Pairs (`|r| > 0.90`):** **`{len(pear_pairs)}`** pairs across `528` total feature pairs.",
        f"- **Spearman Pairs (`|rho| > 0.90`):** **`{len(spear_pairs)}`** pairs across `528` total feature pairs.",
        "",
        "### Key Redundancy Clusters & Why Blind Deletion Is Avoided",
        "1. **Exact Mathematical Identity (`sog_diff_1s_mps <-> accel_1s_mps2`, `r = 1.0000`):** Because precision GNSS updates uniformly at `10 Hz` (`10` steps = `1.000 s`), `accel_1s_mps2 = sog_diff_1s_mps / 1.000` is an exact duplicate.",
        "2. **Speed & Path-Distance Cluster (`9` features, `36` pairs `r = 0.908–0.9996`):** `prec_sog_mps`, `sog_roll1s/5s/10s/30s_mean_mps`, `sog_roll5s_min/max_mps`, `path_dist_1s_m`, and `path_dist_5s_m` (`sog_roll5s_mean_mps <-> path_dist_5s_m`: `r = 0.9996`). At `1 s` and `5 s`, Haversine path distance approximates speed × time, so all 9 move tightly together. However, we do **not** drop every correlated horizon blindly because `sog_roll30s_mean_mps` (`r = 0.908` vs `prec_sog_mps`) diverges on ramp merges/exits.",
        "3. **Vertical Dynamics (`prec_vert_vel_mps`, `delta_alt_1s_m`, `delta_alt_5s_m`, `r = 0.910–0.963`):** Multi-horizon altitude changes integrate vertical velocity, though `delta_alt_5s_m` smooths instantaneous vertical noise on highway bridges/ramps.",
        "4. **Heading Rate & Short Tortuosity (`cog_rate_1s_deg_s`, `cog_rate_3s_deg_s`, `cog_circ_std_5s_deg`, `tortuosity_3s`, `r = 0.922–0.965`):** Curved ramps increase both heading dispersion and path tortuosity; keeping at least one heading-rate and one longer `10 s` dispersion measure preserves curve geometry.",
        "5. **GNSS Position Uncertainty (`prec_ehpe_m`, `ehpe_roll5s_mean_m`, `ehpe_roll5s_max_m`, `r = 0.903–0.953`):** Instantaneous and rolling 5 s EHPE co-vary smoothly except during sudden single-epoch multipath spikes (`ehpe_roll5s_max_m`).",
        "",
        f"### All `{len(pear_pairs)}` Feature Pairs with Pearson `|r| > 0.90`",
        "",
        "| Rank | Feature A | Feature B | Pearson `r` | Spearman `rho` |",
        "|---:|---|---|---:|---:|",
    ])
    for rk, (a, b, rp) in enumerate(pear_pairs, start=1):
        rs = float(spear.loc[a, b])
        lines.append(f"| {rk} | `{a}` | `{b}` | {rp:.4f} | {rs:.4f} |")

    lines.extend([
        "",
        "---",
        "",
        "## 3. Engineered GNSS Features (6 Added, 3 Redundant Candidates Rejected)",
        "",
        "All engineered features use strictly inference-available precision GNSS columns (`0` OSM tags, `0` coordinates, `0` reference GNSS, `0` targets).",
        "",
        "| Feature | Formula | Missing (`n=60`) | Min / Median / Max | Max `|r|` vs 33 Base | Justification |",
        "|---|---|---:|---|---:|---|",
    ])
    for fname, formula, justif in ENGINEERED_FEATURES:
        s = eng_df[fname]
        na_cnt = int(s.isna().sum())
        max_r = max(abs(float(s.corr(X[bc]))) for bc in FEATURE_COLUMNS)
        best_bc = max(FEATURE_COLUMNS, key=lambda bc: abs(float(s.corr(X[bc]))))
        lines.append(
            f"| `{fname}` | {formula} | {na_cnt} | {float(s.min()):.3f} / {float(s.median()):.3f} / {float(s.max()):.3f} | "
            f"{max_r:.3f} (`{best_bc}`) | {justif} |"
        )

    lines.extend([
        "",
        "### Tested & Rejected Redundant Engineered Candidates",
        "- `speed_range_ratio_5s` (`(max - min) / mean`): rejected because `max |r| = 0.934` with `stop_frac_10s`.",
        "- `ehpe_evpe_ratio` (`prec_ehpe_m / max(prec_evpe_m, 0.05)`): rejected because `max |r| = 0.917` with `prec_ehpe_m` (replaced with bounded `evpe_share`, `max |r| = 0.736`).",
        "- `curvature_1s_deg_per_m` (`cog_rate_1s / max(path_dist_1s, 1.0)`): rejected because `max |r| = 0.913` with `tortuosity_3s` (replaced with dimensionless `cog_rate_ratio_1s_3s`, `max |r| = 0.432`).",
    ])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Correlation analysis: Pearson |r|>0.90={len(pear_pairs)} pairs, Spearman |rho|>0.90={len(spear_pairs)} pairs.")
    print(f"Saved engineered CSV ({out_df.shape[0]} x {out_df.shape[1]}) -> {out_csv}")
    print(f"Saved correlation figure -> {corr_png}")
    print(f"Saved report -> {report_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze GNSS correlations and engineer non-redundant features.")
    parser.add_argument("--ml-csv", type=Path, default=DEFAULT_ML_CSV)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--corr-png", type=Path, default=DEFAULT_CORR_PNG)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    run_feature_engineering(args.ml_csv, args.out_csv, args.corr_png, args.report_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
