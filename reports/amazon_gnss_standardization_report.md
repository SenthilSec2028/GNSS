# Amazon Precision GNSS Standardized Dataset — Validation Report

**Generated:** 2026-11-30 16:35:22 UTC  
**Source Data Directory:** `data/raw/amazon_precision_gnss/trajectories`  
**Processed Directory:** `data/processed/amazon_gnss`  
**Combined Output Path:** `data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv`  

---

## 1. Summary of Standardized Processing

All four Amazon Precision GNSS trajectories were ingested, standardized, and synchronized:
- **Whitespace Normalization:** All raw column headers stripped of leading/trailing whitespace (e.g. `' EVPE [m]'` normalized).
- **Key Alignment:** Synchronized on `[GPS Week, GPS TOW [s]]`. Alignment is **100% exact** (zero time discrepancy, $\Delta t = 0.0$ s).
- **Attribute Preservation:** All primary position, velocity, and error metrics preserved for both Reference (`ref_*`) and Precision (`prec_*`) receivers.
- **Attitude Metrics:** Orientation angles (`Roll`, `Pitch`, `Yaw`) preserved for both reference and precision streams where available (Trajectories 03 & 04) and set to `NaN` for Trajectories 01 & 02 without inventing data.
- **Provenance:** `trajectory_id` column added to allow seamless filtered or combined analysis.
- **Label Integrity:** No road labels or speed-based heuristics were applied.

---

## 2. Trajectory Alignment & Row Counts

| Trajectory ID | Precision Rows | Reference Rows | Standardized Rows | GPS Week | TOW Range [s] | Duration | Alignment Status | Attitude Data |
|---|---|---|---|---|---|---|---|---|
| **trajectory_01** | 70,341 | 70,341 | 70,341 | 2103 | 247191.0 – 254225.0 | 7034.0 s (~1.95 h) | Exact (diff=0.0s) | None (NaN) |
| **trajectory_02** | 85,561 | 85,561 | 85,561 | 2103 | 406609.0 – 415165.0 | 8556.0 s (~2.38 h) | Exact (diff=0.0s) | None (NaN) |
| **trajectory_03** | 70,411 | 70,411 | 70,411 | 2116 | 155800.0 – 162841.0 | 7041.0 s (~1.96 h) | Exact (diff=0.0s) | Yes (Roll/Pitch/Yaw) |
| **trajectory_04** | 79,901 | 79,901 | 79,901 | 2116 | 241894.0 – 249884.0 | 7990.0 s (~2.22 h) | Exact (diff=0.0s) | Yes (Roll/Pitch/Yaw) |
| **Total / Combined** | **306,214** | **306,214** | **306,214** | — | — | **30621.0 s (~8.51 h)** | **100% Synchronized** | **2 of 4 Trajectories** |

---

## 3. Schema of Standardized Dataset

Each record contains **27 columns**:

| Column Group | Columns | Description |
|---|---|---|
| **Identifiers & Time** | `trajectory_id`, `gps_week`, `gps_tow_sec` | Trajectory identifier and high-precision GPS ephemeris time |
| **Reference Position (Truth)** | `ref_lat_deg`, `ref_lon_deg`, `ref_alt_m` | Reference receiver WGS-84 coordinates & ellipsoidal altitude |
| **Reference Dynamics & Quality** | `ref_sog_mps`, `ref_cog_deg`, `ref_vert_vel_mps`, `ref_pos_mode`, `ref_ehpe_m`, `ref_evpe_m` | Reference speed-over-ground, course-over-ground, vertical velocity, mode, horizontal & vertical error estimates |
| **Precision Position (Test)** | `prec_lat_deg`, `prec_lon_deg`, `prec_alt_m` | Precision receiver WGS-84 coordinates & ellipsoidal altitude |
| **Precision Dynamics & Quality** | `prec_sog_mps`, `prec_cog_deg`, `prec_vert_vel_mps`, `prec_pos_mode`, `prec_ehpe_m`, `prec_evpe_m` | Precision speed-over-ground, course-over-ground, vertical velocity, mode, horizontal & vertical error estimates |
| **Attitude Angles (Optional)** | `ref_roll_deg`, `ref_pitch_deg`, `ref_yaw_deg`, `prec_roll_deg`, `prec_pitch_deg`, `prec_yaw_deg` | Vehicle attitude in degrees (populated for Trajectories 03 & 04; NaN for 01 & 02) |

---

## 4. Geographic Coverage

- **trajectory_01:** Latitude `[47.577709°, 47.758720°]`, Longitude `[-122.339729°, -122.187664°]`
- **trajectory_02:** Latitude `[47.577676°, 47.758719°]`, Longitude `[-122.339894°, -122.187665°]`
- **trajectory_03:** Latitude `[47.577674°, 47.758721°]`, Longitude `[-122.339897°, -122.187664°]`
- **trajectory_04:** Latitude `[47.577679°, 47.758721°]`, Longitude `[-122.339899°, -122.187665°]`

---

## 5. Output File Inventory

All standardized outputs were saved to `data/processed/amazon_gnss/` without touching original files:
1. `data/processed/amazon_gnss/trajectory_01_standardized.csv` (70,341 rows)
2. `data/processed/amazon_gnss/trajectory_02_standardized.csv` (85,561 rows)
3. `data/processed/amazon_gnss/trajectory_03_standardized.csv` (70,411 rows)
4. `data/processed/amazon_gnss/trajectory_04_standardized.csv` (79,901 rows)
5. `data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv` (306,214 rows total)

Original raw files in `data/raw/amazon_precision_gnss/` remain 100% unaltered.
