"""
Step 15 Reliability, Correctness, Performance & Usability Test Suite.

Covers:
  1. Low-speed heading-gated NaN handling vs genuine sensor dropout & startup NaNs
  2. Transparent residential/non-service OSM display taxonomy preserving raw_ml_class
  3. Safe large-trajectory chunked loading (>15k epochs), disk cache, and safety caps
  4. Single shared HMM + feature extraction reuse when compare_all_models=True
  5. Dashboard Step 15 UI elements & API metadata
  6. Unchanged SHA-256 checksums for ALL protected models, datasets, labels, Step 13 & Step 14 artifacts
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.services.pipeline_service as ps_mod  # noqa: E402
from app.main import app  # noqa: E402
from app.services.inference_v2 import LOCAL_STREET, OTHER_ROAD, apply_display_taxonomy  # noqa: E402

PROTECTED_FULL_SHA256 = {
    "data/labels/seattle/seattle_human_review_decisions_v1.csv": "e96bcb567461ed62e170830716b15414b1013afc2fd37003b80e9953aa872806",
    "data/processed/amazon_gnss/human_verified_ml_features.csv": "7ebdf2fb9dfcd582c99cda8704ebf2edd49c61640937b3070a69b27271a89f59",
    "data/processed/amazon_gnss/amazon_gnss_features_v2.csv": "99eb510ff2d0371248aece2e3f137a73bda413463b20a50346f41d2f9f3813c5",
    "data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv": "57a299a339bfc59d5bab5c84e03bf953c08d7d5341b76894d19a6a4332d8e0db",
    "data/labels/seattle/seattle_roads_labeled_v2.geojson": "570849533c7bdedf1157bfa39b12ddfbe2c3fea11ef8358c639f43d04be7c200",
    "data/labels/seattle/seattle_advanced_predictions_v1.csv": "38ba4793cf1ab434d6e57f0290dae9f0f6705f94c5d84cb5b022cdca2479414b",
    "ml/models/seattle_exploratory_logreg_v1.joblib": "3cbb60904c297370026ab3d74c67a2d632f138dcbff9bab4e6355e5f388fed5a",
    "ml/models/seattle_exploratory_rf_v1.joblib": "6fb2dc2fce6c2cb85f6993e9b04837c736ea1164845d1e55d590f58b3df43d92",
    "ml/models/seattle_final_gnss_only_set_a_v1.joblib": "f2da21092cb18869836da267ad3b5d667865b3d70b999c5e952ee307f3fe144b",
    "ml/models/seattle_final_tag_free_multi_set_f_v1.joblib": "b02b3dbd67151aa0cdaec1476ada0238f095345530972748564a4a8dd2e0300a",
    "ml/models/seattle_final_osm_assisted_set_g_v1.joblib": "d135abf6a75ee9883e790d3cd98ae07398a9223a2b7fa90e085149e40529d210",
    "ml/models/seattle_final_models_manifest_v1.json": "f79bc9ae7493a04469259c5f71ae2b15d6b0e602e098f896924ddabe9c5b995a",
    "reports/step11_independent_validation_report.md": "e80e21937d49989b4852539bc505d34250abee7933f3f48c4da16819b44ac003",
    "reports/step14_full_trajectory_validation_report.md": "2d0b2aebffbb07dabd1284fcb0acfea69726010fba9ca758e8aab30094a782bb",
    "reports/step14_model_comparison.csv": "b07b488afcc4b6f69b3a938d8eb3bc8fb3cc13abfac48a2fb1b08042c9c91153",
    "reports/step14_trajectory_summary.csv": "f1a61f66b460e9f60471ad8f9fd6eb72614ff8423cb7a69ea0333c75e1856aa7",
    "reports/step14_classification_distribution.csv": "d5551b2b201bce9f1b8d3d47dcac8dfcef8373eaea0e46930056cbf72ba912ab",
    "reports/step14_map_matching_evaluation.csv": "4eb13fcfb7da4b37d41255390f1d0c75e9abcf27d85fb88c3f9c13f00b5b5ffc",
    "data/runtime/step14_full_validation.db": "c2daa68130db29a41b09caad4973a8fcb6aa45289316bc0d89a5e8886717a40d",
    "data/runtime/gnss_app_local.db": "841d2129664dd179827409a744dd3b5de93ddd3eff4fab7193ca4e26edce8867",
}


def _sha256_full(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp_db = tmp_path_factory.mktemp("step15_db") / "test_step15.db"
    prev = os.environ.get("GNSS_TEST_SQLITE_PATH")
    os.environ["GNSS_TEST_SQLITE_PATH"] = str(tmp_db)
    try:
        with TestClient(app) as tc:
            yield tc
    finally:
        if prev is None:
            os.environ.pop("GNSS_TEST_SQLITE_PATH", None)
        else:
            os.environ["GNSS_TEST_SQLITE_PATH"] = prev


def test_residential_and_other_road_taxonomy_unit():
    assert apply_display_taxonomy("SERVICE_ROAD", "residential", 0.08, 0.65, "complete", "x") == (
        LOCAL_STREET,
        "osm_residential_local_street(raw_ml=SERVICE_ROAD)",
    )
    assert apply_display_taxonomy("SERVICE_ROAD", "living_street", 0.08, 0.65, "complete", "x")[0] == LOCAL_STREET
    assert apply_display_taxonomy("SERVICE_ROAD", "primary_link", 0.12, 0.65, "complete", "x")[0] == OTHER_ROAD
    assert apply_display_taxonomy("SERVICE_ROAD", "unclassified", 0.12, 0.65, "complete", "x")[0] == OTHER_ROAD
    assert apply_display_taxonomy("SERVICE_ROAD", "service", 0.05, 0.65, "complete", "orig")[0] == "SERVICE_ROAD"
    # Never hide uncertainty or unexpected missingness
    assert apply_display_taxonomy("UNCERTAIN", "residential", 0.50, 0.65, "complete", "abstain")[0] == "UNCERTAIN"
    assert apply_display_taxonomy("SERVICE_ROAD", "residential", 0.08, 0.65, "unexpected_missing", "err")[0] == "UNCERTAIN"
    assert apply_display_taxonomy("SERVICE_ROAD", "residential", 0.08, 0.65, "startup_incomplete", "st")[0] == "UNCERTAIN"
    assert apply_display_taxonomy("HIGHWAY", "motorway", 0.92, 0.65, "complete", "hw")[0] == "HIGHWAY"


def test_low_speed_gated_vs_sensor_dropout_and_residential_real_data(client: TestClient):
    pipe = client.app.state.pipeline
    sl = pipe.load_sample_slice("trajectory_01", start_epoch=0, max_epochs=2500)

    # Compare legacy Step 12 vs Step 15 on identical HMM context
    ctx = pipe.prepare_shared_context(sl, trajectory_id="t1_s15_cmp", stride=10)
    leg = pipe.classify_with_context(ctx, model_tier="primary", use_step15_rules=False)["points"]
    v2 = pipe.classify_with_context(ctx, model_tier="primary", use_step15_rules=True)["points"]

    leg_unc_ins = [p for p in leg if p["abstention_reason"].startswith("insufficient_valid_features")]
    v2_gated = [p for p in v2 if p["missingness_status"] == "low_speed_gated"]
    v2_startup_unc = [p for p in v2 if p["missingness_status"] == "startup_incomplete"]

    # Legacy had 20 insufficient_valid_features (17 post-startup low-speed + 3 startup)
    assert len(leg_unc_ins) == 20
    assert len(v2_startup_unc) == 3
    assert all(p["predicted_class"] == "UNCERTAIN" for p in v2_startup_unc)
    assert len(v2_gated) >= 17
    for p in v2_gated:
        assert p["unexpected_missing_count"] == 0
        assert p["expected_gated_missing_count"] > 0
        assert p["confidence_level"] != "high"  # Capped honestly when median-imputed!

    # Residential roads must NEVER display as SERVICE_ROAD while raw_ml_class stays SERVICE_ROAD
    res_pts = [p for p in v2 if p["matched_highway"] == "residential"]
    assert len(res_pts) > 0
    for p in res_pts:
        assert p["predicted_class"] != "SERVICE_ROAD"
        if p["raw_ml_class"] == "SERVICE_ROAD":
            assert p["predicted_class"] == LOCAL_STREET
            assert p["prob_service_road"] is not None

    # Inject genuine moving heading-sensor dropout -> MUST still emit UNCERTAIN (unexpected_missing)!
    corrupt = sl.copy()
    moving_mask = (corrupt.index >= 400) & (corrupt.index <= 460) & (corrupt["prec_sog_mps"] >= 5.0)
    assert int(moving_mask.sum()) > 10
    corrupt.loc[moving_mask, "prec_cog_deg"] = np.nan
    out_corr = pipe.process_trajectory(corrupt, trajectory_id="t1_cog_drop", model_tier="primary", stride=10)["points"]
    dropped_anchors = [p for p in out_corr if 400 <= p["epoch_idx"] <= 460 and (p["sog_mps"] or 0) >= 5.0]
    assert len(dropped_anchors) > 0
    for p in dropped_anchors:
        assert p["missingness_status"] == "unexpected_missing"
        assert p["predicted_class"] == "UNCERTAIN"
        assert p["raw_ml_class"] == "UNCERTAIN"


def test_large_trajectory_chunked_load_and_safety_limits(client: TestClient):
    # Beyond old 15,000-epoch cap (20,000 epochs) -> disk_csv mode, zero dropped epochs
    r = client.post("/api/samples/load/trajectory_01?start_epoch=0&max_epochs=20000")
    assert r.status_code == 200
    body = r.json()
    assert body["point_count"] == 20000
    assert body["raw_storage_mode"] == "disk_csv"
    tid = body["trajectory_id"]

    # Process full 20,000 epochs through API -> exact 2,001 ordered 1 Hz anchors
    rp = client.post(
        "/api/process-trajectory",
        json={"trajectory_id": tid, "model_tier": "primary", "compare_all_models": True, "stride": 10},
    )
    assert rp.status_code == 200
    pb = rp.json()
    assert pb["latest_run"]["n_epochs"] == 20000
    assert pb["latest_run"]["n_anchors"] == 2001
    assert pb["hmm_runs_executed"] == 1
    assert len(pb["raw_points_map"]) <= 1200  # DB JSON kept compact
    epochs = [p["epoch_idx"] for p in pb["points"]]
    assert epochs[0] == 0 and epochs[-1] == 19999
    assert epochs == sorted(epochs) and len(epochs) == len(set(epochs))

    # Safety limits still enforced
    assert client.post("/api/samples/load/trajectory_01?max_epochs=100001").status_code == 422
    pipe = client.app.state.pipeline
    big_df = pd.DataFrame({"prec_lat_deg": [47.6], "prec_lon_deg": [-122.3]})
    big_df = pd.concat([big_df] * 100001, ignore_index=True)
    with pytest.raises(ValueError, match="maximum safe limit"):
        pipe.parse_and_validate_gnss_df(big_df, default_traj_id="too_big")


def test_compare_all_models_reuses_single_hmm(client: TestClient, monkeypatch):
    call_counter = {"n": 0}
    orig_viterbi = ps_mod.run_viterbi_on_stream

    def counting_viterbi(*args, **kwargs):
        call_counter["n"] += 1
        return orig_viterbi(*args, **kwargs)

    monkeypatch.setattr(ps_mod, "run_viterbi_on_stream", counting_viterbi)

    l = client.post("/api/samples/load/trajectory_02?start_epoch=0&max_epochs=2500")
    assert l.status_code == 200
    tid = l.json()["trajectory_id"]

    r = client.post(
        "/api/process-trajectory",
        json={"trajectory_id": tid, "model_tier": "primary", "compare_all_models": True, "stride": 10},
    )
    assert r.status_code == 200
    body = r.json()
    assert call_counter["n"] == 1, f"Expected 1 HMM call, got {call_counter['n']}"
    assert body["hmm_runs_executed"] == 1
    digests = {v["context_digest"] for v in body["comparison_by_tier"].values()}
    assert len(digests) == 1 and next(iter(digests)) == body["context_digest"]
    assert set(body["comparison_by_tier"].keys()) == {"primary", "secondary", "baseline"}


def test_step15_dashboard_and_models_metadata(client: TestClient):
    m = client.get("/api/models").json()
    assert "LOCAL_STREET" in m["display_categories"]
    assert "OTHER_ROAD" in m["display_categories"]
    assert m["missingness_policy"]["rule"] == "step15_physical_gate_provenance"
    assert m["max_sample_epochs"] == 100000

    html = client.get("/").text
    for tok in ("LOCAL_STREET", "OTHER_ROAD", "Raw ML Class", "Missingness", "max=\"100000\""):
        assert tok in html, f"Missing Step 15 dashboard token: {tok}"


def test_all_protected_artifacts_unchanged():
    for rel, expected_sha in PROTECTED_FULL_SHA256.items():
        path = PROJECT_ROOT / rel
        assert path.is_file(), f"Missing protected file: {rel}"
        actual = _sha256_full(path)
        assert actual == expected_sha, f"CHECKSUM CHANGED: {rel}\n expected={expected_sha}\n actual={actual}"
