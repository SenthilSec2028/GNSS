# QGIS Long Term Release (LTR) Installation Guide for Windows 64-bit

**Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Project Directory:** `E:\GNSS`  
**Status:** **Pre-installation preparation complete — awaiting user approval before downloading or installing any software.**

> [!IMPORTANT]
> **Project File & Software Safety:**
> - **No installers were downloaded and no software was installed silently or automatically.**
> - **No GIS plugins were installed.**
> - Both `data/labels/seattle/seattle_human_review_queue_v1.csv` and `data/labels/seattle/seattle_human_review_working_v1.csv` remain completely untouched (`120` rows, `0` human labels filled).

---

## 1. System Compatibility & Disk Space Check

Verified on this Windows machine (`2026-12-07`):

| Check | Observed Value | Status |
|---|---|---|
| **Operating System** | Windows 11 Home Single Language, Version `25H2` (Build `26200`) | **Compatible** (Windows 10/11 64-bit supported) |
| **CPU Architecture** | `AMD64` (`64bit`, `WindowsPE`) | **Compatible** (64-bit Windows build required) |
| **Existing QGIS Install** | None found (`PATH`, `Program Files`, `OSGeo4W`, `AppData`, Registry) | **Clean** (no conflicting older version) |
| **Free Space on `C:\`** | **`191.85 GB` (`178.68 GiB`)** free of `301.20 GB` | **Sufficient** (QGIS needs ~`3–5 GB` installed + ~`1.4 GB` installer) |
| **Free Space on `E:\`** | **`202.93 GB` (`189.00 GiB`)** free of `209.71 GB` | **Sufficient** for GNSS project & QGIS project files |

---

## 2. Official Download Link & Recommended Installer

- **Official QGIS Download Page:** [https://qgis.org/download/](https://qgis.org/download/)
- **Current Official Windows Long Term Release (LTR):** **QGIS 3.44 'Solothurn' LTR** (`3.44.16` minor release listed on `qgis.org`)

### Which Installer to Choose (and Why)
Under **Download for Windows → Offline (Standalone) Installers**, choose:
- **Long Term Version for Windows (`QGIS 3.44 LTR` 64-bit Standalone `.msi` Installer)**

**Why this installer is recommended for this project:**
1. **All-in-one & beginner-friendly:** A single signed Windows `.msi` package installs QGIS together with GDAL, PROJ, Python, and Qt in one standard wizard—no manual package tree selection required.
2. **Long Term Release (LTR) stability:** LTR builds receive bug fixes without rapid UI changes, keeping Delimited Text (`CSV`), GeoJSON, GeoPackage, and XYZ aerial imagery workflows predictable.
3. **Why NOT the OSGeo4W Network Installer (`osgeo4w-setup.exe`):** OSGeo4W is intended for advanced/enterprise users managing multiple side-by-side QGIS versions or custom GDAL toolchains.
4. **Why NOT third-party mirrors:** Only download directly from the official `qgis.org/download/` portal.

*(Note: When clicking Download on `qgis.org/download/`, you may see an optional donation prompt—click **"Skip it and go to download"** or donate if you choose.)*

---

## 3. Step-by-Step Beginner Installation Instructions

*(Proceed only once you are ready and approve installing QGIS on Windows.)*

1. **Download the Installer:**
   - Open [https://qgis.org/download/](https://qgis.org/download/) in your browser.
   - Click **Skip it and go to download** (if prompted), expand **Offline (Standalone) Installers**, and download **Long Term Version for Windows (QGIS 3.44 LTR, 64-bit `.msi`)**.
2. **Verify & Launch the Installer:**
   - Double-click the downloaded `QGIS-OSGeo4W-3.44.x-...-Setup.msi` file in your `Downloads` folder.
   - If Windows SmartScreen / User Account Control (UAC) prompts, verify the publisher (`Open Source Geospatial Foundation`) and allow installation.
3. **Follow the Setup Wizard (Keep Defaults):**
   - **Welcome screen:** Click **Next**.
   - **End-User License Agreement:** Check **I accept the terms in the License Agreement** → click **Next**.
   - **Destination Folder & Components (Keep Defaults):** Leave the default path **`C:\Program Files\QGIS 3.44.x\`** unchanged and keep standard defaults (**Desktop shortcut** / **Start Menu** shortcuts enabled). Leave any optional external sample GIS datasets unchecked unless wanted.
   - **Ready to Install:** Click **Install** and wait 2–5 minutes for extraction and registration to finish.
   - Click **Finish**.
4. **Keep Clean Defaults First:**
   - Do **not** install third-party QGIS plugins yet. Once QGIS launches, the built-in **Data Source Manager** (`Delimited Text`, `Vector`, and `XYZ Tiles` for Esri World Imagery) already handles everything needed for [seattle_manual_review_setup_report.md](file:///E:/GNSS/reports/seattle_manual_review_setup_report.md).

---

## 4. Post-Installation Verification Steps

After you finish installing QGIS, verify that it launches cleanly and inspect the installed version:

1. **GUI Launch Check:**
   - Open Windows **Start Menu** → search **QGIS Desktop 3.44** (not *QGIS Browser* or *OSGeo4W Shell*) and launch it.
   - Confirm the main window opens without missing-DLL errors, then check **Help → About** to verify the version reads **`3.44.x-Solothurn`**.
2. **Optional Terminal Check (Read-Only):**
   Run the following command in PowerShell to confirm the installed executable path and version:
   ```powershell
   Get-ChildItem 'C:\Program Files\QGIS*\bin\qgis-ltr-bin.exe' | Select-Object FullName, @{N='Version';E={$_.VersionInfo.ProductVersion}}
   ```
3. **Confirm GNSS Project Files Stayed Untouched:**
   Ensure `data/labels/seattle/seattle_human_review_queue_v1.csv` and `data/labels/seattle/seattle_human_review_working_v1.csv` still have `120` rows and blank `human_review_label` fields before starting review in QGIS.

---

## 5. Next Step (Awaiting Your Approval)

- **Please confirm whether you want to download and run the official `QGIS 3.44 LTR` 64-bit standalone `.msi` installer from `https://qgis.org/download/`** (either manually via your browser using the steps above, or let me know if you want assisted winget/command steps after your approval).
- Once QGIS is installed and verified, follow Section 3 of [seattle_manual_review_setup_report.md](file:///E:/GNSS/reports/seattle_manual_review_setup_report.md) to load `seattle_human_review_working_v1.csv` (`prec_lon_deg`, `prec_lat_deg`) and `seattle_roads_labeled_v2.geojson` and begin inspecting the `26` `service_road` candidates.
