# QGIS Installation Status Diagnostic Report

**Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Workspace:** `E:\GNSS`  
**Diagnosis Timestamp:** `2026-12-07 16:56 UTC` (`22:26 IST`)  
**Verdict:** **QGIS is NOT installed on this PC, and no QGIS `.msi` installer has been downloaded or executed here yet.**

> [!NOTE]
> All checks below were strictly read-only. No installers were downloaded or executed, no software was installed or uninstalled, no registry/environment variables were modified, no plugins were added, and both review CSVs (`seattle_human_review_queue_v1.csv` and `seattle_human_review_working_v1.csv`) remain byte-for-byte untouched.

---

## 1. Checks Performed & Results

| Diagnostic Area | Scope Checked | Result |
|---|---|---|
| **Windows Downloads Folder (Recursive)** | Shell path `%USERPROFILE%\Downloads` (verified unredirected in `User Shell Folders`) across all subfolders | **0** QGIS/OSGeo installers or partial `.crdownload`/`.tmp` files. Only `.msi` files present are `node-v26.13.0-x64.msi` and `Ulaa-Offline-Installer-v2.51.1.msi`. |
| **Browser Download & Visit History (Read-Only Copy)** | Chrome (`Default`, `Profile 3`), Microsoft Edge (`Default`), and Brave (`Default`) SQLite `History` databases | **0** QGIS/OSGeo downloads and **0** visits to `qgis.org` in any browser profile. (Latest Chrome download: `2026-12-07 00:55:17`; latest Brave download: `2026-12-02 19:00:19`.) |
| **Windows Installer Activity (`MsiInstaller` Event Log & `%TEMP%`)** | Last `15` Windows Application `MsiInstaller` events, `HKCR\Installer\Products`, and `%TEMP%` MSI/QGIS logs | **0** QGIS/OSGeo MSI events and **0** interrupted/failed MSI installs. Most recent MSI transactions were `2026-12-06 21:50:16–21:50:39` (`Office 16 Click-to-Run` and `VC++ 2022 Runtime`, status `0` success). |
| **Windows Apps → Installed Apps & Store / Winget** | `HKLM` & `HKCU` Uninstall (`64-bit` + `32-bit`, `43` app entries scanned), `Get-AppxPackage *QGIS*`, `winget list --name QGIS` | **0** QGIS/OSGeo entries (`winget`: `No installed package found matching input criteria`). |
| **Standard & Custom Install Directories** | `PATH`, `C:\Program Files`, `C:\Program Files (x86)`, `C:\OSGeo4W*`, `%LOCALAPPDATA%\Programs`, `Desktop`, Start Menu, `E:\`, running processes | **0** QGIS executables or directories found. |
| **Installer Signature & Size Verification** | N/A | Skipped — no QGIS installer file exists on disk to verify. |

---

## 2. Exact Diagnosis

- **Installer Availability:** **Not present.** No QGIS `.msi` or `.exe` installer exists in `%USERPROFILE%\Downloads` or any subfolder, and no browser download record exists in Chrome, Edge, or Brave.
- **Installation Status:** **Not started / Not installed.** Windows Installer event logs and `%TEMP%` confirm no `msiexec` QGIS installation was started, interrupted, or rolled back on this machine.
- **Likely Cause of Failed Detection:** QGIS was either not yet downloaded/installed on **this local Windows machine** (for example, downloaded/installed on another device, in a non-checked private/incognito session to a folder outside `Downloads` that didn't install, or the user step hasn't run on `LENOVO` yet). It is **not** a false negative from sandbox permissions or a partial install.

---

## 3. Protected GNSS Project Files Status (`PASS`)

Verified byte-for-byte intact (`145,004` bytes each, identical `SHA-256` prefix `a66834644ae910dd`):
- `data/labels/seattle/seattle_human_review_queue_v1.csv`
- `data/labels/seattle/seattle_human_review_working_v1.csv`

---

## 4. Exact Next Action for You

Choose one option and reply to confirm before any download or system action is taken:

1. **Option A — Download & Install QGIS LTR Locally (Recommended for GIS Review):**
   - Open [https://qgis.org/download/](https://qgis.org/download/) in your browser, download **Offline (Standalone) Installers → Long Term Version for Windows (`QGIS 3.44 LTR`, 64-bit `.msi`)** into `%USERPROFILE%\Downloads`, and run the `.msi` wizard keeping default paths (`C:\Program Files\QGIS 3.44.x\`), **or** explicitly approve if you would like me to assist with installing **QGIS LTR** via `winget` / official `qgis.org` `.msi`.
   - Once installed, tell me and I will verify the QGIS launch, version, path, GDAL/PROJ versions, and CSV/GeoJSON driver support.
2. **Option B — Tell Me a Custom Path (If Installed Elsewhere):**
   - If QGIS is installed under a custom drive or portable directory not listed above, paste the exact folder path (or confirm if it was installed on another computer) so I can verify directly.
3. **Option C — Review Without QGIS Now:**
   - Open `data/labels/seattle/seattle_human_review_working_v1.csv` in Excel/LibreOffice and use `osm_map_url` + `osm_way_url` in your browser as outlined in [seattle_manual_review_setup_report.md](file:///E:/GNSS/reports/seattle_manual_review_setup_report.md).
