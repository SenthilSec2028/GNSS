# Final Pipeline Architecture (Step 12)

**Official Project Title:** DEVELOPING MAP-MATCHING: AI–ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD  
**Version:** `1.0.0` (Frozen Academic Prototype)

---

## 1. End-to-End Architecture Diagram

```mermaid
flowchart TD
    A["Precision GNSS Stream (10 Hz / 1 Hz Anchors)"] --> B["Causal GNSS Feature Extractor (46 features)"]
    C["Seattle OSM Geometry (Tag-Free LineStrings & Endpoint Graph)"] --> D["Tag-Free Geom/Degree Extractor (4 features)"]
    C2["Optional OSM Neighbor Tags + Match QC"] --> E["OSM-Assisted Context Extractor (10 extra features)"]

    B --> F["Primary: Set F (50 Tag-Free Features)"]
    D --> F
    B --> G["Secondary: Set G (60 OSM-Assisted Features)"]
    D --> G
    E --> G
    B --> H["Baseline: Set A (46 GNSS-Only Features)"]

    M["Manifest SHA-256 Verification (seattle_final_models_manifest_v1.json)"] --> I["Frozen 5-Model Soft-Raw-Vote Ensemble"]
    F --> I
    G --> I
    H --> I

    I --> J{"Schema, Inf & Missingness Gate (<=20% NA, Core Speed Present)"}
    J -- "Fail" --> U1["UNCERTAIN (invalid_input)"]
    J -- "Pass" --> K{"Optional Road-Context Arterial Gate (primary/secondary/tertiary away from MW)"}
    K -- "True & P(HW) < 0.65" --> ART["URBAN_ARTERIAL_OR_COLLECTOR"]
    K -- "False" --> L{"Conservative Agreement Gate (>=4/5 Agree & P>=0.65 or P<=0.35)"}
    L -- "HW >= 4/5 & P >= 0.65" --> HW["HIGHWAY"]
    L -- "SR >= 4/5 & P <= 0.35" --> SR["SERVICE_ROAD"]
    L -- "Otherwise" --> U2["UNCERTAIN (abstain)"]
```

---

## 2. Pipeline Components & Scripts

| Stage | Script / Artifact | Responsibility |
|---|---|---|
| Base GNSS Features (v2) | `scripts/build_seattle_gnss_features_v2.py` | Produces `33` strictly causal precision-GNSS kinematic & quality features (zero coordinates, zero reference GNSS). |
| Advanced Feature Builders | `scripts/advanced_gnss_classification_optimization.py` | Adds `10` kinematic ratios, `3` causal `10 s` distribution stats, and `16` road-network/match-QC features (read-only). |
| Leakage Audit & Ablation | `scripts/step11_independent_validation.py` | Audits all `62` features, isolates tag-free `Set F` (`50`) vs. `Set G` (`60`) vs. `Set A` (`46`), runs `LOZO`/`LOTO`/CIs. |
| Model Freezing | `scripts/step12_train_freeze_models.py` | Trains final `5`-model ensembles strictly on `60` human-verified segments; freezes `.joblib` bundles + SHA-256 manifest. |
| Inference CLI | `scripts/predict_road_class.py` | Verifies manifest SHA-256, checks schema/inf/missingness, separates `URBAN_ARTERIAL_OR_COLLECTOR`, applies conservative abstention. |
| Human-Review Workbench | `app/manual_review_app.py` | Browser-based manual verification app with Esri/OSM overlays for resolving flagged `UNCERTAIN` candidates. |

---

## 3. Input Schema & Safeguards (`scripts/predict_road_class.py`)

- **Model Tier Selection:** `--model-tier primary` (`Set F`, default), `--model-tier secondary` (`Set G`), or `--model-tier baseline` (`Set A`).
- **SHA-256 Verification:** Before deserializing any `.joblib` bundle, `load_verified_bundle()` verifies the exact SHA-256 digest and feature list against `ml/models/seattle_final_models_manifest_v1.json`.
- **Hard Schema & Invalid-Input Checks:**
  - Missing required feature column → raises `ValueError` listing missing columns.
  - Any `inf` / `-inf` feature value → raises `ValueError` listing affected columns.
  - Row with `> 20%` missing required features OR missing `prec_sog_mps` / `sog_roll10s_mean_mps` → outputs `predicted_class = "UNCERTAIN"`, `confidence_level = "invalid_input"`, `prob_highway = NaN`, `model_agreement_count = 0` (prevents misleading confidence).
- **Optional Non-Binary Separation:** Supplying `osm_highway`, `prox_min_mw_dist_m`, and `prox_mw_parallel_int` enables automatic `URBAN_ARTERIAL_OR_COLLECTOR` separation when `prob_highway < 0.65` and the road is `primary`/`secondary`/`tertiary` non-parallel or `> 60 m` from any motorway.

---

## 4. Reproducible Usage Commands

```powershell
# Primary model (Tag-Free Multi, Set F, 50 features)
uv run python scripts/predict_road_class.py --model-tier primary --input-csv <input_features.csv> --output-csv <predictions.csv>

# Secondary model (OSM-Assisted Multi, Set G, 60 features)
uv run python scripts/predict_road_class.py --model-tier secondary --input-csv <input_features.csv> --output-csv <predictions.csv>

# Baseline model (GNSS-Only, Set A, 46 features)
uv run python scripts/predict_road_class.py --model-tier baseline --input-csv <input_features.csv> --output-csv <predictions.csv>
```

---

## 5. Output Schema

Every output row contains: optional identifiers (`queue_id`, `matched_osm_id`, `corridor_zone_id`, `trajectory_id`), `model_tier`, `model_name`, `predicted_class` (`HIGHWAY`, `SERVICE_ROAD`, `URBAN_ARTERIAL_OR_COLLECTOR`, `UNCERTAIN`), `prob_highway`, `prob_service_road`, `model_agreement_count` (`0–5`), `confidence_level` (`high`, `medium`, `low`, `invalid_input`), `missing_feature_count`, `abstention_reason`, and `label_provenance` (`final_prototype_inference`).
