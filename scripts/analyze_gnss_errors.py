"""
Analyze horizontal position errors between precision and reference GNSS.

Reads:
  data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv

Calculations:
  - Haversine distance in meters between (prec_lat_deg, prec_lon_deg) and (ref_lat_deg, ref_lon_deg)
  - Mean, Median, RMSE, 95th Percentile, and Maximum horizontal error (per-trajectory & overall)
  - Additional metrics: STD, P50, P68 (1-sigma), P99

Visualizations:
  - 2D trajectory path comparisons (Precision vs Reference ground truth)
  - Horizontal error over time for each trajectory and combined
  - Cumulative Distribution Function (CDF) and error distribution histogram

Outputs:
  - reports/visualizations/amazon_gnss_error/
      trajectory_01_path.png
      trajectory_01_error_timeseries.png
      trajectory_02_path.png
      trajectory_02_error_timeseries.png
      trajectory_03_path.png
      trajectory_03_error_timeseries.png
      trajectory_04_path.png
      trajectory_04_error_timeseries.png
      all_trajectories_overview.png
      error_distributions.png
  - reports/amazon_gnss_error_analysis_report.md
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_INPUT_CSV = Path("data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv")
DEFAULT_REPORT_PATH = Path("reports/amazon_gnss_error_analysis_report.md")
DEFAULT_FIG_DIR = Path("reports/visualizations/amazon_gnss_error")

# Earth radius in meters (WGS-84 mean radius)
EARTH_RADIUS_M = 6_371_008.8


def haversine_vectorized(
    lat1_deg: np.ndarray,
    lon1_deg: np.ndarray,
    lat2_deg: np.ndarray,
    lon2_deg: np.ndarray,
) -> np.ndarray:
    """
    Compute great-circle distance between two sets of points using Haversine formula.
    Inputs in degrees, output in meters.
    """
    lat1 = np.radians(lat1_deg)
    lon1 = np.radians(lon1_deg)
    lat2 = np.radians(lat2_deg)
    lon2 = np.radians(lon2_deg)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    # Guard against float precision edge cases where a > 1.0
    a = np.clip(a, 0.0, 1.0)
    c = 2.0 * np.arcsin(np.sqrt(a))
    return EARTH_RADIUS_M * c


def compute_statistics(errors_m: np.ndarray) -> dict[str, float]:
    """Calculate descriptive error metrics in meters."""
    return {
        "count": int(len(errors_m)),
        "mean": float(np.mean(errors_m)),
        "median": float(np.median(errors_m)),
        "std": float(np.std(errors_m)),
        "rmse": float(np.sqrt(np.mean(errors_m ** 2))),
        "p50": float(np.percentile(errors_m, 50)),
        "p68": float(np.percentile(errors_m, 68.27)),
        "p95": float(np.percentile(errors_m, 95)),
        "p99": float(np.percentile(errors_m, 99)),
        "max": float(np.max(errors_m)),
        "min": float(np.min(errors_m)),
    }


def plot_trajectory_path(
    traj_id: str,
    df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot 2D trajectory path comparing Precision and Reference."""
    plt.figure(figsize=(10, 8), dpi=150)
    # Downsample slightly for smoother rendering if large
    step = max(1, len(df) // 10000)
    sub = df.iloc[::step]

    plt.plot(
        sub["ref_lon_deg"],
        sub["ref_lat_deg"],
        label="Reference (Ground Truth)",
        color="#1f77b4",
        linewidth=2.0,
        alpha=0.9,
    )
    plt.plot(
        sub["prec_lon_deg"],
        sub["prec_lat_deg"],
        label="Precision GNSS",
        color="#ff7f0e",
        linewidth=1.2,
        linestyle="--",
        alpha=0.8,
    )

    # Mark start and end
    plt.scatter(
        df["ref_lon_deg"].iloc[0],
        df["ref_lat_deg"].iloc[0],
        color="green",
        s=80,
        zorder=5,
        label="Start",
    )
    plt.scatter(
        df["ref_lon_deg"].iloc[-1],
        df["ref_lat_deg"].iloc[-1],
        color="red",
        s=80,
        zorder=5,
        label="End",
    )

    plt.title(f"Vehicle Path Comparison — {traj_id}", fontsize=14, fontweight="bold")
    plt.xlabel("Longitude [deg]", fontsize=12)
    plt.ylabel("Latitude [deg]", fontsize=12)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="best", framealpha=0.9)
    plt.gca().ticklabel_format(useOffset=False, style="plain")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_error_time_series(
    traj_id: str,
    df: pd.DataFrame,
    out_path: Path,
    stats: dict[str, float],
) -> None:
    """Plot horizontal position error over time (elapsed seconds)."""
    t_sec = df["gps_tow_sec"].values - df["gps_tow_sec"].iloc[0]
    errors = df["horiz_error_m"].values

    plt.figure(figsize=(12, 5), dpi=150)
    # Subsample for plotting if needed
    step = max(1, len(df) // 10000)
    plt.plot(
        t_sec[::step],
        errors[::step],
        color="#d62728",
        linewidth=1.0,
        alpha=0.85,
        label="Horizontal Error [m]",
    )

    # Reference threshold lines
    plt.axhline(
        stats["mean"],
        color="blue",
        linestyle="--",
        linewidth=1.5,
        label=f"Mean: {stats['mean']:.3f} m",
    )
    plt.axhline(
        stats["median"],
        color="green",
        linestyle="-.",
        linewidth=1.5,
        label=f"Median: {stats['median']:.3f} m",
    )
    plt.axhline(
        stats["p95"],
        color="purple",
        linestyle=":",
        linewidth=1.5,
        label=f"95th %ile: {stats['p95']:.3f} m",
    )

    plt.title(
        f"Horizontal Position Error Over Time — {traj_id}",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("Elapsed Time [seconds]", fontsize=12)
    plt.ylabel("Horizontal Error [meters]", fontsize=12)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.ylim(bottom=0)
    plt.legend(loc="upper right", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_combined_overview(
    df: pd.DataFrame,
    fig_dir: Path,
    overall_stats: dict[str, float],
) -> None:
    """Plot multi-trajectory overview and error distributions (CDF & Boxplot)."""
    # 1. 4-Panel Path Comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=150)
    traj_ids = df["trajectory_id"].unique()

    for idx, (ax, tid) in enumerate(zip(axes.flat, traj_ids)):
        sub = df[df["trajectory_id"] == tid]
        step = max(1, len(sub) // 5000)
        s = sub.iloc[::step]
        ax.plot(s["ref_lon_deg"], s["ref_lat_deg"], label="Ref", color="#1f77b4", lw=1.5)
        ax.plot(s["prec_lon_deg"], s["prec_lat_deg"], label="Prec", color="#ff7f0e", lw=1.0, ls="--")
        ax.set_title(f"{tid} (n={len(sub):,})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Lon [deg]", fontsize=9)
        ax.set_ylabel("Lat [deg]", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.legend(loc="best", fontsize=8)

    plt.suptitle("Amazon Precision GNSS — Trajectory Paths Overview", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "all_trajectories_overview.png")
    plt.close()

    # 2. Error Distributions: Boxplot & CDF
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

    # Boxplot by trajectory (log scale or clipped to 99th percentile for clarity)
    data_by_traj = [df[df["trajectory_id"] == tid]["horiz_error_m"].values for tid in traj_ids]
    bp = ax1.boxplot(
        data_by_traj,
        tick_labels=traj_ids,
        showmeans=True,
        meanline=True,
        showfliers=False,  # Suppress extreme outliers for visualization clarity
        patch_artist=True,
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("#aec7e8")
    ax1.set_title("Horizontal Error Distribution by Trajectory (No Outliers)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Horizontal Error [meters]", fontsize=11)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # CDF
    for tid in traj_ids:
        errs = np.sort(df[df["trajectory_id"] == tid]["horiz_error_m"].values)
        cdf = np.arange(1, len(errs) + 1) / len(errs)
        ax2.plot(errs, cdf, label=tid, linewidth=1.5)

    all_errs = np.sort(df["horiz_error_m"].values)
    all_cdf = np.arange(1, len(all_errs) + 1) / len(all_errs)
    ax2.plot(all_errs, all_cdf, label="Overall Combined", color="black", linewidth=2.0, linestyle="--")

    ax2.axvline(overall_stats["p95"], color="purple", linestyle=":", label=f"Overall 95%: {overall_stats['p95']:.2f} m")
    ax2.set_xlim(0, max(5.0, overall_stats["p95"] * 1.5))
    ax2.set_title("Empirical Cumulative Distribution Function (CDF)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Horizontal Error [meters]", fontsize=11)
    ax2.set_ylabel("Cumulative Probability", fontsize=11)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    plt.savefig(fig_dir / "error_distributions.png")
    plt.close()


def generate_report(
    overall_stats: dict[str, float],
    per_traj_stats: dict[str, dict[str, float]],
    fig_dir: Path,
    report_path: Path,
) -> str:
    """Format markdown analysis report."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "# Amazon Precision GNSS — Horizontal Error Analysis Report",
        "",
        f"**Generated:** {now_utc}  ",
        f"**Dataset Source:** `data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv`  ",
        f"**Total Observations Analyzed:** {overall_stats['count']:,} epochs (at 10 Hz)  ",
        "",
        "---",
        "",
        "## 1. Methodology",
        "",
        "The horizontal position error was evaluated between the test receiver (`prec_lat_deg`, `prec_lon_deg`) and high-grade ground truth reference (`ref_lat_deg`, `ref_lon_deg`) using the spherical **Haversine formula**:",
        "",
        r"$$d = 2 R \arcsin\left(\sqrt{\sin^2\left(\frac{\Delta \phi}{2}\right) + \cos(\phi_1)\cos(\phi_2)\sin^2\left(\frac{\Delta \lambda}{2}\right)}\right)$$",
        "",
        r"where $R = 6,371,008.8\text{ m}$ (mean WGS-84 radius), $\phi$ is latitude in radians, and $\lambda$ is longitude in radians.",
        "",
        "---",
        "",
        "## 2. Overall Horizontal Error Statistics",
        "",
        "Summary across all **306,214** continuous synchronized epochs (~8.51 total hours of driving):",
        "",
        "| Metric | Error [meters] | Interpretation |",
        "|---|---|---|",
        f"| **Mean Error** | **{overall_stats['mean']:.3f} m** | Average horizontal displacement |",
        f"| **Median (P50)** | **{overall_stats['median']:.3f} m** | 50% of observations fall within this error |",
        f"| **RMSE** | **{overall_stats['rmse']:.3f} m** | Root Mean Square Error (penalizes large excursions) |",
        f"| **Std. Deviation** | **{overall_stats['std']:.3f} m** | Variability around mean error |",
        f"| **68.27% (1-Sigma)** | **{overall_stats['p68']:.3f} m** | Standard circular error probable threshold |",
        f"| **95th Percentile** | **{overall_stats['p95']:.3f} m** | 95% confidence containment boundary |",
        f"| **99th Percentile** | **{overall_stats['p99']:.3f} m** | 99% containment boundary |",
        f"| **Maximum Error** | **{overall_stats['max']:.3f} m** | Peak error excursion |",
        f"| **Minimum Error** | **{overall_stats['min']:.4f} m** | Best-case alignment |",
        "",
        "---",
        "",
        "## 3. Per-Trajectory Breakdown",
        "",
        "| Trajectory ID | Epochs | Mean [m] | Median [m] | RMSE [m] | 95th %ile [m] | Max Error [m] |",
        "|---|---|---|---|---|---|---|",
    ]

    for tid, st in per_traj_stats.items():
        lines.append(
            f"| **{tid}** | {st['count']:,} | {st['mean']:.3f} m | {st['median']:.3f} m | "
            f"{st['rmse']:.3f} m | {st['p95']:.3f} m | {st['max']:.3f} m |"
        )

    lines.extend(
        [
            f"| **Combined Overall** | **{overall_stats['count']:,}** | **{overall_stats['mean']:.3f} m** | "
            f"**{overall_stats['median']:.3f} m** | **{overall_stats['rmse']:.3f} m** | **{overall_stats['p95']:.3f} m** | **{overall_stats['max']:.3f} m** |",
            "",
            "---",
            "",
            "## 4. Key Findings & Map-Matching Implications",
            "",
            f"1. **Sub-Lane Accuracy:** The overall median error is **{overall_stats['median']:.3f} m**, and the mean error is **{overall_stats['mean']:.3f} m**, well within the typical width of a standard highway lane (3.5 to 3.75 meters).",
            f"2. **Highway vs. Service Road Ambiguity:** Service/frontage roads frequently run parallel to highways at lateral separations of 10 to 25 meters. With an overall 95th percentile error of **{overall_stats['p95']:.3f} m** and RMSE of **{overall_stats['rmse']:.3f} m**, GNSS position alone can occasionally bridge across adjacent carriageways during brief multipath excursions (max error up to {overall_stats['max']:.2f} m).",
            "3. **Value of Multi-Sensor Context:** This demonstrates why pure geometric nearest-road snapping is insufficient and why temporal kinematic features (speed, acceleration, heading dynamics, course over ground) are critical to distinguish highway vs. service road travel.",
            "",
            "---",
            "",
            "## 5. Visualizations Inventory",
            "",
            "Generated high-resolution figures saved under `reports/visualizations/amazon_gnss_error/`:",
            "- `all_trajectories_overview.png` — 4-panel overview of all vehicle routes",
            "- `error_distributions.png` — Boxplots and Cumulative Distribution Function (CDF) curves",
            "- `trajectory_01_path.png` & `trajectory_01_error_timeseries.png`",
            "- `trajectory_02_path.png` & `trajectory_02_error_timeseries.png`",
            "- `trajectory_03_path.png` & `trajectory_03_error_timeseries.png`",
            "- `trajectory_04_path.png` & `trajectory_04_error_timeseries.png`",
        ]
    )

    report_text = "\n".join(lines) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    return report_text


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze GNSS horizontal position errors.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    args.fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset: {args.input}...")
    use_cols = [
        "trajectory_id",
        "gps_week",
        "gps_tow_sec",
        "ref_lat_deg",
        "ref_lon_deg",
        "prec_lat_deg",
        "prec_lon_deg",
    ]
    df = pd.read_csv(args.input, usecols=use_cols)
    print(f"Loaded {len(df):,} rows.")

    print("Calculating horizontal position error via Haversine formula...")
    df["horiz_error_m"] = haversine_vectorized(
        df["prec_lat_deg"].values,
        df["prec_lon_deg"].values,
        df["ref_lat_deg"].values,
        df["ref_lon_deg"].values,
    )

    overall_stats = compute_statistics(df["horiz_error_m"].values)
    print("\nOverall Statistics (meters):")
    for k, v in overall_stats.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    per_traj_stats: dict[str, dict[str, float]] = {}
    print("\nPer-Trajectory Statistics:")
    for tid in df["trajectory_id"].unique():
        sub = df[df["trajectory_id"] == tid]
        st = compute_statistics(sub["horiz_error_m"].values)
        per_traj_stats[tid] = st
        print(f"  {tid}: mean={st['mean']:.3f}m, median={st['median']:.3f}m, rmse={st['rmse']:.3f}m, p95={st['p95']:.3f}m, max={st['max']:.3f}m")

        # Generate individual trajectory plots
        print(f"  Plotting path & error time-series for {tid}...")
        plot_trajectory_path(tid, sub, args.fig_dir / f"{tid}_path.png")
        plot_error_time_series(tid, sub, args.fig_dir / f"{tid}_error_timeseries.png", st)

    print("Generating combined overview and distribution plots...")
    plot_combined_overview(df, args.fig_dir, overall_stats)

    print(f"Writing report to {args.report}...")
    generate_report(overall_stats, per_traj_stats, args.fig_dir, args.report)
    print("Done!")

    return 0


if __name__ == "__main__":
    sys.exit(main())
