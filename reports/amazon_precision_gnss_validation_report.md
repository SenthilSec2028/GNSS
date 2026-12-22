# Amazon Precision GNSS Dataset — Inspection & Validation Report

**Location:** `data\raw\amazon_precision_gnss`  
**Date of Inspection:** 2026-11-30  
**Status:** Read-only inspection completed (no files modified, moved, or deleted)

---

## 1. Directory Structure & File Format

The dataset directory contains four trajectory folders (`trajectory_01` to `trajectory_04`). The files are stored as standard CSV files (`precision_gnss.csv` and `reference_gnss.csv`) rather than multi-sheet binary Excel workbooks (`.xlsx`/`.xls`), meaning there are no internal sheet names.

```
data\raw\amazon_precision_gnss\
├── trajectories\
│   ├── trajectory_01\
│   │   ├── precision_gnss.csv
│   │   └── reference_gnss.csv
│   ├── trajectory_02\
│   │   ├── precision_gnss.csv
│   │   └── reference_gnss.csv
│   ├── trajectory_03\
│   │   ├── precision_gnss.csv
│   │   └── reference_gnss.csv
│   └── trajectory_04\
│       ├── precision_gnss.csv
│       └── reference_gnss.csv
```
*(Note: A duplicate copy exists at the root `amazon_precision_gnss\trajectory_XX` along with standard macOS archive metadata `__MACOSX`; binary byte-comparison confirms the root and subfolder CSVs are identical).*

---

## 2. File Overview, Row Counts & Schema

All files have **0 missing values (0 nulls)** across all rows and columns.

| Trajectory | Stream | File Name | Rows | Columns | File Size (MB) | Nulls |
|---|---|---|---|---|---|---|
| **01** | Precision | `precision_gnss.csv` | 70,341 | 11 | 5.69 MB | 0 |
| | Reference | `reference_gnss.csv` | 70,341 | 11 | 5.87 MB | 0 |
| **02** | Precision | `precision_gnss.csv` | 85,561 | 11 | 6.91 MB | 0 |
| | Reference | `reference_gnss.csv` | 85,561 | 11 | 7.13 MB | 0 |
| **03** | Precision | `precision_gnss.csv` | 70,411 | 14 | 6.69 MB | 0 |
| | Reference | `reference_gnss.csv` | 70,411 | 14 | 7.25 MB | 0 |
| **04** | Precision | `precision_gnss.csv` | 79,901 | 14 | 7.57 MB | 0 |
| | Reference | `reference_gnss.csv` | 79,901 | 14 | 8.21 MB | 0 |
| **Total** | | | **306,214** pairs | | **55.32 MB** | **0** |

### Column Definitions

- **Trajectories 01 & 02 (11 Columns):**
  `['GPS Week', 'GPS TOW [s]', 'Pos Mode', 'Lat [deg]', 'Lon [deg]', 'Alt Ellips [m]', 'SOG [m/s]', 'COG [deg]', 'Vert Vel [m/s]', 'EHPE [m]', 'EVPE [m]']`
  *(Note: In Trajectory 01 & 02 `reference_gnss.csv`, `EVPE [m]` has a leading space `' EVPE [m]'` in the raw header).*
- **Trajectories 03 & 04 (14 Columns — includes attitude/IMU angles):**
  Adds `Roll [deg]`, `Pitch [deg]`, and `Yaw [deg]`.

---

## 3. Timestamp Alignment & Sampling Rate

Timestamping is recorded via standard GNSS ephemeris time: **GPS Week** and **GPS Time of Week (TOW) in seconds**.

| Trajectory | GPS Week | GPS TOW Range [s] | Duration | Nominal Rate (Hz) | Timestamp Alignment (Precision vs Reference) |
|---|---|---|---|---|---|
| **trajectory_01** | 2103 | 247,191.0 – 254,225.0 | 7,034.0 s (~1.95 h) | 10.0 Hz (Δt = 0.1 s) | **100% Exact Match** (max diff = 0.0 s, exact row-for-row match) |
| **trajectory_02** | 2103 | 406,609.0 – 415,165.0 | 8,556.0 s (~2.38 h) | 10.0 Hz (Δt = 0.1 s) | **100% Exact Match** (max diff = 0.0 s, exact row-for-row match) |
| **trajectory_03** | 2116 | 155,800.0 – 162,841.0 | 7,041.0 s (~1.96 h) | 10.0 Hz (Δt = 0.1 s) | **100% Exact Match** (max diff = 0.0 s, exact row-for-row match) |
| **trajectory_04** | 2116 | 241,894.0 – 249,884.0 | 7,990.0 s (~2.22 h) | 10.0 Hz (Δt = 0.1 s) | **100% Exact Match** (max diff = 0.0 s, exact row-for-row match) |

---

## 4. Geographic Coverage & Positioning Modes

All four trajectories were recorded in the Greater Seattle / Puget Sound area, Washington, USA:
- **Latitude Range:** `47.577673° N` to `47.758720° N`
- **Longitude Range:** `-122.339933° W` to `-122.187657° W`

### Positioning Modes (`Pos Mode`) Distribution:
- **Reference Stream:** High percentage of Fix/DGPS/RTK ground-truth quality (`Mode 1` and `Mode 2` dominant).
- **Precision Stream:** High percentage of Float/Carrier-phase and DGPS solutions (`Mode 3`, `Mode 4`, `Mode 5`).

---

## 5. Summary & Assessment for Project Objectives

1. **Format:** The data is clean, well-formed CSV (not Excel `.xlsx`), with 0 nulls across all 612,428 individual records (306,214 synchronized epochs).
2. **Alignment:** Timestamp alignment between the test receiver (`precision_gnss.csv`) and reference receiver (`reference_gnss.csv`) is 1:1 and exact to 10 Hz across all 4 trajectories.
3. **Suitability:** Unlike NGSIM (which only covered an isolated ~500 m section of US-101 mainline freeway), this Amazon Precision dataset contains actual vehicle GNSS coordinates spanning highways (e.g., I-5, I-405, SR-520) and complex urban arterial/service roads in the Seattle metropolitan area.
