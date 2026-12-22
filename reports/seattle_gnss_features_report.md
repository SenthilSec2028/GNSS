# Seattle GNSS-Only Unlabeled Feature Dataset Report

**Generated:** 2026-12-03 18:09:51 UTC  
**Source Trajectory File (Unmodified):** `data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv` (`306,214` rows)  
**Output Feature Dataset:** `data/processed/amazon_gnss/amazon_gnss_features.csv` (`306,214` rows × `38` cols; `1 Hz` anchors: `30,625`)  

> **Unlabeled & Leakage-Free Guarantee:** This dataset contains **zero labels** (no OSM priors, no automated imagery labels, no human labels). It excludes raw coordinates (`prec_lat_deg`, `prec_lon_deg`, `prec_alt_m`), attitude (`Roll`/`Pitch`/`Yaw`), all `ref_*` columns, all HMM map-matching outputs, and all OSM tags.

---

## 1. Timestamp Cadence & Boundary Validation

Inspection of `amazon_gnss_all_trajectories.csv` confirmed that raw precision GNSS measurements update at a uniform **10.0 Hz (`dt = 0.100 s`)** cadence across all 4 trajectories (`0` gaps > `0.25 s`, `0` repeated/stationary coordinate runs while moving `> 2 m/s`). Meanwhile, prior HMM map-matching (`run_seattle_map_matching.py`) operated at **1 Hz** and step-interpolated across `10`-row blocks. To prevent both `0.1 s` GNSS velocity quantization spikes and `1 Hz -> 10 Hz` block correlation:
- All derivatives (`accel`, `jerk`, `cog_rate`, `delta_alt`, `road_grade`, `tortuosity`) are computed strictly **within** each `trajectory_id` over **`1.0 s` (`10`-row), `3.0 s` (`30`-row), `5.0 s` (`50`-row), and `10.0 s` (`100`-row)** horizons rather than `0.1 s` single-frame steps.
- Heading derivatives and circular standard deviations are speed-gated (`prec_sog_mps >= 1.5 m/s`) to suppress stationary COG noise.
- `is_1hz_anchor` (`True` every 10th epoch) is provided so downstream training scripts can sample cleanly at `1 Hz` (`30,625` rows) or construct `10 Hz` sequences.

| `trajectory_id` | Total Rows | `1 Hz` Anchors | Monotonic Time | Zero/Neg `dt` | `min dt` (s) | `max dt` (s) | TOW Range (s) |
|---|---:|---:|---|---:|---:|---:|---|
| **trajectory_01** | 70,341 | 7,035 | `True` | 0 | 0.1000 | 0.1000 | 247191.0 – 254225.0 |
| **trajectory_02** | 85,561 | 8,557 | `True` | 0 | 0.1000 | 0.1000 | 406609.0 – 415165.0 |
| **trajectory_03** | 70,411 | 7,042 | `True` | 0 | 0.1000 | 0.1000 | 155800.0 – 162841.0 |
| **trajectory_04** | 79,901 | 7,991 | `True` | 0 | 0.1000 | 0.1000 | 241894.0 – 249884.0 |

---

## 2. Schema & Feature Definitions

### Identifiers / Sampling Metadata (`5` columns — Excluded from Predictive `X`)
`trajectory_id, gps_week, gps_tow_sec, epoch_idx_in_traj, is_1hz_anchor`

### Predictive GNSS-Only Features (`33` columns)

| Feature Column | Missing Count | Missing (%) | Min | Median | Max | Definition |
|---|---:|---:|---:|---:|---:|---|
| `prec_sog_mps` | 0 | 0.00% | 0.000 | 9.200 | 31.690 | Precision GNSS instantaneous speed over ground (m/s) |
| `prec_vert_vel_mps` | 0 | 0.00% | -2.350 | 0.000 | 2.530 | Precision GNSS vertical velocity (m/s) |
| `prec_ehpe_m` | 0 | 0.00% | 0.020 | 0.130 | 65.530 | Estimated horizontal position error reported by precision receiver (m) |
| `prec_evpe_m` | 0 | 0.00% | 0.040 | 0.190 | 8.640 | Estimated vertical position error reported by precision receiver (m) |
| `prec_pos_mode` | 0 | 0.00% | 1.000 | 4.000 | 5.000 | Precision receiver positioning mode code (integer 1-5) |
| `sog_diff_1s_mps` | 40 | 0.01% | -4.930 | 0.000 | 4.210 | Speed change over 1.0 s (10-epoch lag, m/s) |
| `accel_1s_mps2` | 40 | 0.01% | -4.930 | 0.000 | 4.210 | Longitudinal acceleration over 1.0 s lag (m/s^2) |
| `accel_3s_mps2` | 120 | 0.04% | -4.317 | 0.000 | 2.350 | Longitudinal acceleration over 3.0 s (30-epoch) lag (m/s^2) |
| `jerk_1s_mps3` | 80 | 0.03% | -3.410 | 0.000 | 4.220 | Change in 1.0 s acceleration over 1.0 s lag (m/s^3) |
| `delta_alt_1s_m` | 40 | 0.01% | -4.044 | 0.002 | 4.795 | Relative altitude change over 1.0 s lag (m; raw altitude excluded) |
| `delta_alt_5s_m` | 200 | 0.07% | -11.768 | 0.009 | 9.362 | Relative altitude change over 5.0 s lag (m; raw altitude excluded) |
| `path_dist_1s_m` | 36 | 0.01% | 0.002 | 9.294 | 97.686 | Cumulative Haversine path distance over past 1.0 s (m) |
| `path_dist_5s_m` | 196 | 0.06% | 0.026 | 46.208 | 190.682 | Cumulative Haversine path distance over past 5.0 s (m) |
| `road_grade_5s_pct` | 82,514 | 26.95% | -70.758 | 0.140 | 29.236 | 100 * delta_alt_5s_m / path_dist_5s_m when path_dist_5s_m >= 10 m, else NaN |
| `cog_rate_1s_deg_s` | 85,718 | 27.99% | 0.000 | 0.644 | 41.875 | Circular heading change rate over 1.0 s (deg/s), gated by speed >= 1.5 m/s |
| `cog_rate_3s_deg_s` | 92,188 | 30.11% | 0.000 | 0.372 | 59.958 | Circular heading change rate over 3.0 s (deg/s), gated by speed >= 1.5 m/s |
| `cog_circ_std_5s_deg` | 79,331 | 25.91% | 0.067 | 0.817 | 210.668 | Circular standard deviation of COG over past 5.0 s (deg), gated by mean speed >= 1.5 m/s |
| `cog_circ_std_10s_deg` | 72,620 | 23.72% | 0.089 | 1.804 | 190.622 | Circular standard deviation of COG over past 10.0 s (deg), gated by mean speed >= 1.5 m/s |
| `tortuosity_3s` | 82,212 | 26.85% | 1.000 | 1.000 | 21.068 | Path distance / chord distance over 3.0 s (>= 1.0) when chord >= 5 m, else NaN |
| `tortuosity_10s` | 72,534 | 23.69% | 1.000 | 1.001 | 17.450 | Path distance / chord distance over 10.0 s (>= 1.0) when chord >= 15 m, else NaN |
| `sog_roll1s_mean_mps` | 0 | 0.00% | 0.000 | 9.194 | 31.650 | Causal rolling 1.0 s (10-epoch) mean of prec_sog_mps |
| `sog_roll1s_std_mps` | 0 | 0.00% | 0.000 | 0.074 | 2.126 | Causal rolling 1.0 s (10-epoch) std of prec_sog_mps |
| `sog_roll5s_mean_mps` | 0 | 0.00% | 0.004 | 9.081 | 31.592 | Causal rolling 5.0 s (50-epoch) mean of prec_sog_mps |
| `sog_roll5s_std_mps` | 0 | 0.00% | 0.000 | 0.322 | 5.415 | Causal rolling 5.0 s (50-epoch) std of prec_sog_mps |
| `sog_roll5s_min_mps` | 0 | 0.00% | 0.000 | 7.450 | 31.470 | Causal rolling 5.0 s (50-epoch) minimum of prec_sog_mps |
| `sog_roll5s_max_mps` | 0 | 0.00% | 0.010 | 10.520 | 31.690 | Causal rolling 5.0 s (50-epoch) maximum of prec_sog_mps |
| `sog_roll10s_mean_mps` | 0 | 0.00% | 0.005 | 8.807 | 31.502 | Causal rolling 10.0 s (100-epoch) mean of prec_sog_mps |
| `sog_roll10s_std_mps` | 0 | 0.00% | 0.000 | 0.629 | 7.294 | Causal rolling 10.0 s (100-epoch) std of prec_sog_mps |
| `sog_roll30s_mean_mps` | 0 | 0.00% | 0.007 | 7.978 | 30.911 | Causal rolling 30.0 s (300-epoch) mean of prec_sog_mps |
| `sog_roll30s_std_mps` | 0 | 0.00% | 0.000 | 1.984 | 8.624 | Causal rolling 30.0 s (300-epoch) std of prec_sog_mps |
| `stop_frac_10s` | 0 | 0.00% | 0.000 | 0.000 | 1.000 | Fraction of past 10.0 s epochs with prec_sog_mps < 0.5 m/s |
| `ehpe_roll5s_mean_m` | 0 | 0.00% | 0.027 | 0.136 | 65.530 | Causal rolling 5.0 s mean of prec_ehpe_m |
| `ehpe_roll5s_max_m` | 0 | 0.00% | 0.030 | 0.170 | 65.530 | Causal rolling 5.0 s max of prec_ehpe_m |

---

## 3. Missingness Explanation

- **Startup Horizon NaNs:** Exact lag features (`1s`, `3s`, `5s`, `10s`) are `NaN` for the initial `10–100` frames (`0.01%–0.13%`) of each trajectory because no cross-trajectory lookback is permitted.
- **Speed-Gated Heading Features (`cog_rate_*`, `cog_circ_std_*`):** Intentionally set to `NaN` (~`28%–30%` of epochs) whenever speed `< 1.5 m/s`, because stationary GNSS COG fluctuates randomly.
- **Chord-Gated Geometry (`tortuosity_*`, `road_grade_5s_pct`):** Intentionally `NaN` when displacement over the window is below the minimum physical threshold (`< 5 m` over 3s, `< 10 m` over 5s, `< 15 m` over 10s) to avoid division-by-near-zero distortion.
- **Infinite Values:** `0` across all `306,214` rows × `33` features.
