# Seattle GNSS-Only Unlabeled Feature Dataset Report (v2)

**Generated:** 2026-12-03 18:16:22 UTC  
**Source Trajectory File (Unmodified):** `data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv` (`306,214` rows)  
**Output Feature Dataset (v2):** `data/processed/amazon_gnss/amazon_gnss_features_v2.csv` (`306,214` rows × `38` cols; `1 Hz` anchors: `30,625`)  
**Preserved v1 Artifacts:** `scripts/build_seattle_gnss_features.py`, `data/processed/amazon_gnss/amazon_gnss_features.csv`, and `reports/seattle_gnss_features_report.md` were left unchanged.  

> **Unlabeled & Leakage-Free Guarantee:** This v2 dataset contains **zero labels** (no OSM priors, no automated imagery labels, no human labels). It excludes raw coordinates (`prec_lat_deg`, `prec_lon_deg`, `prec_alt_m`), attitude (`Roll`/`Pitch`/`Yaw`), all `ref_*` columns, all HMM map-matching outputs, and all OSM tags.

---

## 1. What Changed in v2

- **Complete-Window Fix for `path_dist_1s_m` and `path_dist_5s_m`:** In v1, `step_dist[0]` (`NaN`) was zero-filled before rolling sums, producing a `9`-interval (`0.9 s`) sum at `epoch_idx_in_traj = 9` and a `49`-interval (`4.9 s`) sum at `epoch_idx_in_traj = 49`. In v2, `step_dist[0]` stays `NaN`, so sums are emitted only when a full `10`-interval (`1.0 s`) or `50`-interval (`5.0 s`) displacement window exists (`first valid epoch_idx_in_traj = 10` for `path_dist_1s_m` with `10` startup `NaN`s per trajectory / `40` total, and `first valid epoch_idx_in_traj = 50` for `path_dist_5s_m` with `50` startup `NaN`s per trajectory / `200` total).
- **Audit-Driven Report Corrections:** Clarified exact startup `NaN` counts (`10`–`100` frames across lag/path/chord features), distinguished endpoint-gated `cog_rate_*` from rolling-mean-speed-gated `cog_circ_std_*`, documented circular std `> 180°` behavior, and documented unclipped position-derived outliers.
- **No Silent Clipping or Row Dropping:** Extreme kinematic/position-derived values are retained verbatim so robust handling can be selected explicitly during model development.

---

## 2. Timestamp Cadence, Trajectory Boundaries & Startup Window Verification

All features are computed strictly within each `trajectory_id` over uniform **10.0 Hz (`dt = 0.1000 s`)** timestamps (`0` zero/negative steps, `0` gaps > `0.1000 s`).

| `trajectory_id` | Total Rows | `1 Hz` Anchors | Monotonic Time | `min/max dt` (s) | TOW Range (s) | `path_dist_1s_m` Startup NaNs / First Valid | `path_dist_5s_m` Startup NaNs / First Valid |
|---|---:|---:|---|---:|---|---:|---:|
| **trajectory_01** | 70,341 | 7,035 | `True` | 0.1000 / 0.1000 | 247191.0 – 254225.0 | 10 / idx `10` | 50 / idx `50` |
| **trajectory_02** | 85,561 | 8,557 | `True` | 0.1000 / 0.1000 | 406609.0 – 415165.0 | 10 / idx `10` | 50 / idx `50` |
| **trajectory_03** | 70,411 | 7,042 | `True` | 0.1000 / 0.1000 | 155800.0 – 162841.0 | 10 / idx `10` | 50 / idx `50` |
| **trajectory_04** | 79,901 | 7,991 | `True` | 0.1000 / 0.1000 | 241894.0 – 249884.0 | 10 / idx `10` | 50 / idx `50` |

---

## 3. Schema & Summary Statistics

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
| `path_dist_1s_m` | 40 | 0.01% | 0.002 | 9.294 | 97.686 | Cumulative Haversine path distance over complete 1.0 s (10 intervals, m) |
| `path_dist_5s_m` | 200 | 0.07% | 0.026 | 46.209 | 190.682 | Cumulative Haversine path distance over complete 5.0 s (50 intervals, m) |
| `road_grade_5s_pct` | 82,514 | 26.95% | -70.758 | 0.140 | 29.236 | 100 * delta_alt_5s_m / path_dist_5s_m when path_dist_5s_m >= 10 m, else NaN |
| `cog_rate_1s_deg_s` | 85,718 | 27.99% | 0.000 | 0.644 | 41.875 | Circular heading change rate over 1.0 s (deg/s), gated by both endpoints >= 1.5 m/s |
| `cog_rate_3s_deg_s` | 92,188 | 30.11% | 0.000 | 0.372 | 59.958 | Circular heading change rate over 3.0 s (deg/s), gated by both endpoints >= 1.5 m/s |
| `cog_circ_std_5s_deg` | 79,331 | 25.91% | 0.067 | 0.817 | 210.668 | Circular standard deviation of COG over past 5.0 s (deg), gated by 5s mean speed >= 1.5 m/s |
| `cog_circ_std_10s_deg` | 72,620 | 23.72% | 0.089 | 1.804 | 190.622 | Circular standard deviation of COG over past 10.0 s (deg), gated by 10s mean speed >= 1.5 m/s |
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

## 4. Missingness, Speed Gates, Circular Dispersion & Position-Derived Outliers

### Startup Missing Values
- Exact startup missing counts per trajectory (multiplied by `4` trajectories across the combined CSV): `10` frames (`40` total, `0.01%`) for `1.0 s` lags (`sog_diff_1s_mps`, `accel_1s_mps2`, `delta_alt_1s_m`) and complete-window `path_dist_1s_m`; `20` frames (`80` total, `0.03%`) for `jerk_1s_mps3`; `30` frames (`120` total, `0.04%`) for `accel_3s_mps2` (and `tortuosity_3s` startup); `50` frames (`200` total, `0.07%`) for `delta_alt_5s_m`, complete-window `path_dist_5s_m` (and `road_grade_5s_pct` startup); `100` frames (`400` total, `0.13%`) for `tortuosity_10s` startup.
- Causal rolling speed/EHPE summaries (`sog_roll*`, `stop_frac_10s`, `ehpe_roll*`) use `min_periods=1` within each trajectory and have `0` missing values.

### Heading-Feature Speed Gates & Circular Standard Deviation > 180°
- **Endpoint-Gated Heading Rates (`cog_rate_1s_deg_s`, `cog_rate_3s_deg_s`):** Set to `NaN` (`85,718` / `27.99%` and `92,188` / `30.11%`) unless **both** endpoints `t` and `t - lag` satisfy `prec_sog_mps >= 1.5 m/s` (and positive valid `dt`).
- **Window-Mean-Speed-Gated Circular Std (`cog_circ_std_5s_deg`, `cog_circ_std_10s_deg`):** Set to `NaN` (`79,331` / `25.91%` and `72,620` / `23.72%`) unless the causal rolling-window **mean** speed over the `5.0 s` (`50`-frame) or `10.0 s` (`100`-frame) window is `>= 1.5 m/s`.
- **Circular Standard Deviation > 180°:** Both features use Mardia's circular standard deviation `degrees(sqrt(-2 * ln(R_bar)))`, which is mathematically unbounded above `180°` as the mean resultant length `R_bar -> 0` (widely dispersed or opposing headings within a window). In v2, `cog_circ_std_5s_deg` has `1` row `> 180°` (max `210.668°`) and `cog_circ_std_10s_deg` has `1` row `> 180°` (max `190.622°`). Values are preserved unclipped.

### Chord Gating & Unclipped Position-Derived Outliers
- **Minimum-Displacement Guards:** `road_grade_5s_pct` requires `path_dist_5s_m >= 10.0 m` (`82,514` NaN / `26.95%`); `tortuosity_3s` requires `chord_3s >= 5.0 m` (`82,212` NaN / `26.85%`); `tortuosity_10s` requires `chord_10s >= 15.0 m` (`72,534` NaN / `23.69%`).
- **Position-Derived Outliers (Unclipped):** Because `path_dist_*`, `delta_alt_*`, and `chord_*` derive from `prec_lat_deg`/`prec_lon_deg`/`prec_alt_m` rather than `prec_sog_mps`, GNSS multipath or receiver-error spikes can produce extreme values even when the chord/distance gate passes: e.g., `road_grade_5s_pct` spans `-70.758%` to `29.236%` (minimum at `trajectory_03`, `gps_tow_sec=157045.4`, `prec_sog_mps=0.02 m/s`, `path_dist_5s_m=11.071 m`, `delta_alt_5s_m=-7.834 m`), `tortuosity_3s` reaches `21.068` (`trajectory_04`, `gps_tow_sec=243146.4`, `prec_ehpe_m=21.27 m`), `tortuosity_10s` reaches `17.450`, and `path_dist_1s_m` reaches `97.686 m`.
- **Modeling Policy:** No values are silently clipped and no rows are dropped in this preparation artifact. Tree-based models handle heavy tails directly, whereas linear/neural models can apply explicit winsorization or `prec_ehpe_m` quality filtering during model development.
- **Infinite Values:** `0` across all `306,214` rows × `33` features.
