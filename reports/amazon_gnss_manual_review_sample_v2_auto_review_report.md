# Automated Preliminary Visual Review Report — Seattle GNSS Sample (`v2`)

**Generated:** 2026-12-03 17:51:34 UTC  
**Blank Template (Unmodified):** `data/labels/seattle/amazon_gnss_manual_review_sample_v2.csv` (`200` rows)  
**Auto-Reviewed Output CSV:** `data/labels/seattle/amazon_gnss_manual_review_sample_v2_auto_review.csv` (`200` rows × `34` cols)  
**Independent Imagery Source:** `Esri_World_Imagery_z18` (zoom 18, ~0.4 m/px aerial orthophotography)  

> **CRITICAL DISCLAIMER:** All `auto_review_label` entries are **automated preliminary visual assessments**, **NOT human-verified ground truth**. No OSM-derived columns (`prior_road_class`, `prior_label_rule`, `matched_highway`, `osm_service_subtype`, etc.) were used as evidence. Both `human_review_label` and `reviewer_notes` remain 100% blank. This 200-row sample is stratified for diagnostics and must NOT be used to estimate full-dataset class proportions.

---

## 1. Counts by Preliminary Category & Confidence

| `auto_review_label` | Count | Share (%) | `high` Conf | `medium` Conf | `low` Conf |
|---|---:|---:|---:|---:|---:|
| **highway** | 45 | 22.5% | 41 | 4 | 0 |
| **service_road** | 14 | 7.0% | 0 | 14 | 0 |
| **ambiguous** | 141 | 70.5% | 69 | 19 | 53 |
| **Total** | **200** | **100.0%** | **110** | **37** | **53** |

### Breakdown by Sampling Stratum & GNSS Stream

```
auto_review_label      highway  service_road  ambiguous
sample_stratum                                         
ambiguous_nominal            0             1         47
highway_nominal             32             0         16
low_conf_or_high_snap       11             2         35
ref_prec_disagreement        1             1         18
service_road_nominal         1            10         25
```

```
auto_review_label  highway  service_road  ambiguous
stream                                             
precision               25             6         63
reference               20             8         78
```

---

## 2. Rows Requiring Human Verification

In total, **101 / 200** rows are flagged for priority human verification (street-level imagery, trajectory track continuity, or full QGIS check):

1. **All `medium` or `low` confidence rows (`90` rows — `37` medium, `53` low):**
   - **Provisional `service_road` urban alleys & parking-perimeter lanes (`14` rows):** `REV_0053, REV_0062, REV_0065, REV_0066, REV_0068, REV_0069, REV_0071, REV_0077, REV_0082, REV_0083, REV_0110, REV_0157, REV_0180, REV_0187`. Overhead imagery shows narrow through-capable urban alleys between buildings (`REV_0053`, `REV_0065`–`REV_0069`, `REV_0077`, `REV_0082`, `REV_0083`, `REV_0157`, `REV_0180`, `REV_0187`) and perimeter access lanes (`REV_0062`, `REV_0071`, `REV_0110`), but **street-level imagery / signage** is needed to confirm public alley/service-road status vs. private driveway or side street.
   - **Tree canopy, building shadows, and rooftop offsets (`low` confidence):** Rows where tall downtown buildings or roadside trees obscure the roadway (`REV_0003`, `REV_0016`, `REV_0023`, `REV_0025`, `REV_0044`, `REV_0049`, `REV_0055`, `REV_0058`–`REV_0060`, `REV_0063`, `REV_0064`, `REV_0067`, `REV_0072`–`REV_0075`, `REV_0078`, `REV_0079`, `REV_0084`, `REV_0105`, `REV_0107`, `REV_0118`, `REV_0119`, `REV_0121`, `REV_0124`, `REV_0129`, `REV_0131`, `REV_0133`, `REV_0138`, `REV_0139`, `REV_0145`, `REV_0148`, `REV_0151`, `REV_0155`, `REV_0170`, `REV_0173`, `REV_0181`, `REV_0183`–`REV_0185`, `REV_0192`, `REV_0196`, `REV_0199`).
   - **Overpasses, stack interchanges & heading-mismatch crossings:** `REV_0017`, `REV_0024`, `REV_0034`, `REV_0089`, `REV_0113`, `REV_0141`, `REV_0175`, `REV_0178` — require checking the continuous trajectory track to verify vertical level (upper bridge vs. lower tunnel/ramp).
   - **Divided expressway-beside-rail & ramp transition cases:** `REV_0008`, `REV_0028`, `REV_0032`, `REV_0081`, `REV_0158`, `REV_0168`, `REV_0176` — confirm controlled-access status vs. surface express arterial.
2. **Suspected tunnel-lid park locations (`5` rows):** `REV_0005, REV_0009, REV_0038, REV_0039, REV_0150` — aerial imagery shows only park lawns/trees above suspected highway tunnels; marked `ambiguous` under the imagery-visibility rule until verified against tunnel portal trajectory tracks.
3. **All `ref_prec_disagreement` pairs (`20` rows: `REV_0181`–`REV_0200`):** Paired `reference` and `precision` coordinates for the same timestamp where urban canyon scatter or shoulder offset shifts the point onto adjacent buildings/sidewalks.

---

## 3. Integrity Verification

- **Blank `human_review_label`:** `200 / 200`
- **Blank `reviewer_notes`:** `200 / 200`
- **Original `30` columns preserved unchanged:** `True`
- **Added columns (`4`):** `auto_review_label`, `evidence_source`, `evidence_notes`, `review_confidence`
