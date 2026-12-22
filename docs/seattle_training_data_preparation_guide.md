# Seattle Training-Data Preparation Guide

This guide explains how to run [prepare_seattle_training_data.py](file:///E:/GNSS/scripts/prepare_seattle_training_data.py) after completing manual human review of the Seattle GNSS sample.

> [!IMPORTANT]
> **Human Review Required:** `auto_review_label` (automated imagery assessments) and `prior_road_class` (OSM map-matching priors) are **not** verified ground truth. The script uses **only** `human_review_label` and stops without creating any output files if any row has a blank or invalid human label.

---

## 1. Prerequisites

1. Start from a working copy such as [amazon_gnss_manual_review_sample_v2_working.csv](file:///E:/GNSS/data/labels/seattle/amazon_gnss_manual_review_sample_v2_working.csv) (`200` rows: `94` `stream=precision`, `106` `stream=reference`), keeping the original blank templates and source files unmodified.
2. Inspect points in QGIS against independent imagery using [seattle_manual_review_guide.md](file:///E:/GNSS/docs/seattle_manual_review_guide.md) and [seattle_qgis_review_layer_guide.md](file:///E:/GNSS/docs/seattle_qgis_review_layer_guide.md).
3. Populate `human_review_label` for every row using strictly one of:
   - `highway`
   - `service_road`
   - `ambiguous`
4. Verify the precision GNSS feature table exists at [amazon_gnss_features_v2.csv](file:///E:/GNSS/data/processed/amazon_gnss/amazon_gnss_features_v2.csv).

---

## 2. Running the Script

```powershell
uv run python scripts/prepare_seattle_training_data.py `
  --review-csv data/labels/seattle/amazon_gnss_manual_review_sample_v2_working_reviewed.csv
```

### Optional Arguments
- `--features-csv`: Feature source CSV (default: `data/processed/amazon_gnss/amazon_gnss_features_v2.csv`)
- `--output-csv`: Output binary candidate CSV (default: `data/processed/amazon_gnss/seattle_training_candidates_v2.csv`)
- `--report-path`: Output provenance and coverage report (default: `reports/seattle_training_candidates_v2_report.md`)

The script refuses to overwrite any existing `--output-csv` or `--report-path`. Pass new versioned paths if re-running after later review revisions.

---

## 3. Validation Rules & Leakage Controls

When invoked, [prepare_seattle_training_data.py](file:///E:/GNSS/scripts/prepare_seattle_training_data.py) enforces:

1. **No Blank or Invalid Human Labels:** Stops immediately without writing files if any `human_review_label` is blank (`""`) or outside `{highway, service_road, ambiguous}`.
2. **Precision-Stream Exact Join Only:** Filters to `stream=precision` rows and joins against `amazon_gnss_features_v2.csv` on the exact `(trajectory_id, gps_week, gps_tow_sec)` key (`one_to_one`). Any duplicate key or unmatched key aborts execution with diagnostic IDs.
3. **Binary Target Filtering:** Excludes `ambiguous` precision rows from the candidate CSV while recording exact excluded counts and class breakdowns in the report.
4. **Strict Feature Isolation:** Retains only the `33` `FEATURE_COLUMNS` defined in [build_seattle_gnss_features_v2.py](file:///E:/GNSS/scripts/build_seattle_gnss_features_v2.py). Excludes coordinates, attitude, `ref_*` fields, map-matching metrics, OSM tags, `prior_road_class`, `auto_review_label`, and review flags.
5. **Metadata vs. Feature Separation:** Keeps identifiers (`review_id`, `trajectory_id`, `gps_week`, `gps_tow_sec`, `epoch_idx_in_traj`, `is_1hz_anchor`, `stream`, `label_provenance`) and targets (`human_review_label`, `target_highway`) separate from predictive `X`.

---

## 4. Using the Output Safely Downstream

- Select **only** `FEATURE_COLUMNS` from [build_seattle_gnss_features_v2.py](file:///E:/GNSS/scripts/build_seattle_gnss_features_v2.py) as `X`, and `target_highway` (`1` = `highway`, `0` = `service_road`) as `y`.
- Group splits strictly by `trajectory_id` (or contiguous spatial/time blocks)—never random row splits.
- Keep in mind that the `200`-row manual-review sample is stratified for edge-case inspection (`94` precision rows across trajectories); class counts in the candidate CSV do not represent dataset-wide Seattle class prevalence.
