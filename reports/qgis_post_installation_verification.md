# QGIS Post-Installation Verification Report

**Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Workspace:** `E:\GNSS`  
**Verification Timestamp:** `2026-12-07 22:34 IST` (`17:04 UTC`)  
**Overall Verdict:** **VERIFICATION FAILED — QGIS Is Not Present on This Machine**

> [!CAUTION]
> **Not Verified:** No QGIS executable, installation folder, Windows Installer transaction, Store package, or `.msi` installer was found anywhere on `C:\` or `E:\` as of `2026-12-07 22:34 IST`. No plugins were installed, and all GNSS project files and review CSVs remain untouched.

---

## 1. Five-Point Verification Results

| # | Verification Requirement | Status | Observed Result |
|---|---|---|---|
| 1 | **Locate the QGIS executable** | **Not Found** | `0` matches for `qgis`, `qgis-ltr-bin`, or `qgis-bin` on `PATH`, in `C:\Program Files`, `C:\Program Files (x86)`, `C:\OSGeo4W*`, `C:\QGIS*`, `%LOCALAPPDATA%\Programs`, `Desktop`, Start Menu, or `E:\`. |
| 2 | **Confirm installed version** | **Blocked** | `0` QGIS/OSGeo entries in `HKLM` / `HKCU` Uninstall registry keys (`43` entries scanned) and `Get-AppxPackage`. |
| 3 | **Verify QGIS launches successfully** | **Blocked** | Cannot launch QGIS because no binary exists (`Get-Process *qgis*` also returned `0` running processes). |
| 4 | **Check bundled GDAL and PROJ availability** | **Blocked** | No QGIS installation or bundled OSGeo4W `bin\` environment exists on disk to query QGIS's GDAL/PROJ builds. |
| 5 | **Confirm CSV and GeoJSON loading support** | **Blocked** | Cannot test QGIS's `delimitedtext` (CSV) or `ogr` (GeoJSON) providers without an installed QGIS executable/environment. |

---

## 2. System Activity & Directory Timestamps Checked

To rule out non-standard locations or a recent silent failure (checked outside the sandbox, read-only, at `2026-12-07 22:33–22:34 IST`):
- **Recent `MsiInstaller` Windows Events (last 20 minutes):** **`0` events** (`msiexec` did not run on this PC during that window).
- **Recent Directory Modifications:**
  - `%USERPROFILE%\Downloads`: Last modified `2026-12-07 00:55`; zero QGIS/OSGeo `.msi` or `.exe` files present.
  - `C:\Program Files`: Most recent standard app folder is `Microsoft Office` (`2026-12-06 21:49`); zero `QGIS*` folders.
  - `C:\Program Files (x86)`, `%LOCALAPPDATA%\Programs`, `E:\`: Zero recent modifications (`2026-12-02` / `2026-11-28` latest).
  - Drives present: `C:\` and `E:\` only (`D:\` does not exist); user profiles: `LENOVO` and `Public` only.

---

## 3. Protected GNSS Project Files Status (`PASS`)

Verified intact and unmodified (`145,004` bytes each, `SHA-256` prefix `a66834644ae910dd`):
- `data/labels/seattle/seattle_human_review_queue_v1.csv`
- `data/labels/seattle/seattle_human_review_working_v1.csv`

---

## 4. Required Action Before Re-Verification

1. Check if QGIS was installed on **another computer/user account** or extracted into an uncommon path (if so, reply with the exact full path to `qgis-ltr-bin.exe` or `qgis-bin.exe`).
2. Otherwise, run the official **QGIS 3.44 LTR (`64-bit .msi`)** standalone installer from [https://qgis.org/download/](https://qgis.org/download/) on **this Windows PC (`LENOVO`)**, confirm it finishes installing to `C:\Program Files\QGIS 3.44.x\`, and let me know so I can re-run verification.
