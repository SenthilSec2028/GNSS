# Amazon Precision GNSS — Horizontal Error Analysis Report

**Generated:** 2026-11-30 16:39:33 UTC  
**Dataset Source:** `data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv`  
**Total Observations Analyzed:** 306,214 epochs (at 10 Hz)  

---

## 1. Methodology

The horizontal position error was evaluated between the test receiver (`prec_lat_deg`, `prec_lon_deg`) and high-grade ground truth reference (`ref_lat_deg`, `ref_lon_deg`) using the spherical **Haversine formula**:

$$d = 2 R \arcsin\left(\sqrt{\sin^2\left(\frac{\Delta \phi}{2}\right) + \cos(\phi_1)\cos(\phi_2)\sin^2\left(\frac{\Delta \lambda}{2}\right)}\right)$$

where $R = 6,371,008.8\text{ m}$ (mean WGS-84 radius), $\phi$ is latitude in radians, and $\lambda$ is longitude in radians.

---

## 2. Overall Horizontal Error Statistics

Summary across all **306,214** continuous synchronized epochs (~8.51 total hours of driving):

| Metric | Error [meters] | Interpretation |
|---|---|---|
| **Mean Error** | **1.694 m** | Average horizontal displacement |
| **Median (P50)** | **0.231 m** | 50% of observations fall within this error |
| **RMSE** | **10.015 m** | Root Mean Square Error (penalizes large excursions) |
| **Std. Deviation** | **9.870 m** | Variability around mean error |
| **68.27% (1-Sigma)** | **0.531 m** | Standard circular error probable threshold |
| **95th Percentile** | **4.549 m** | 95% confidence containment boundary |
| **99th Percentile** | **28.221 m** | 99% containment boundary |
| **Maximum Error** | **275.874 m** | Peak error excursion |
| **Minimum Error** | **0.0002 m** | Best-case alignment |

---

## 3. Per-Trajectory Breakdown

| Trajectory ID | Epochs | Mean [m] | Median [m] | RMSE [m] | 95th %ile [m] | Max Error [m] |
|---|---|---|---|---|---|---|
| **trajectory_01** | 70,341 | 0.491 m | 0.104 m | 1.288 m | 1.857 m | 25.915 m |
| **trajectory_02** | 85,561 | 0.730 m | 0.077 m | 3.731 m | 2.697 m | 83.534 m |
| **trajectory_03** | 70,411 | 1.477 m | 0.383 m | 3.972 m | 5.796 m | 47.040 m |
| **trajectory_04** | 79,901 | 3.978 m | 0.392 m | 18.818 m | 13.944 m | 275.874 m |
| **Combined Overall** | **306,214** | **1.694 m** | **0.231 m** | **10.015 m** | **4.549 m** | **275.874 m** |

---

## 4. Key Findings & Map-Matching Implications

1. **Sub-Lane Accuracy:** The overall median error is **0.231 m**, and the mean error is **1.694 m**, well within the typical width of a standard highway lane (3.5 to 3.75 meters).
2. **Highway vs. Service Road Ambiguity:** Service/frontage roads frequently run parallel to highways at lateral separations of 10 to 25 meters. With an overall 95th percentile error of **4.549 m** and RMSE of **10.015 m**, GNSS position alone can occasionally bridge across adjacent carriageways during brief multipath excursions (max error up to 275.87 m).
3. **Value of Multi-Sensor Context:** This demonstrates why pure geometric nearest-road snapping is insufficient and why temporal kinematic features (speed, acceleration, heading dynamics, course over ground) are critical to distinguish highway vs. service road travel.

---

## 5. Visualizations Inventory

Generated high-resolution figures saved under `reports/visualizations/amazon_gnss_error/`:
- `all_trajectories_overview.png` — 4-panel overview of all vehicle routes
- `error_distributions.png` — Boxplots and Cumulative Distribution Function (CDF) curves
- `trajectory_01_path.png` & `trajectory_01_error_timeseries.png`
- `trajectory_02_path.png` & `trajectory_02_error_timeseries.png`
- `trajectory_03_path.png` & `trajectory_03_error_timeseries.png`
- `trajectory_04_path.png` & `trajectory_04_error_timeseries.png`
