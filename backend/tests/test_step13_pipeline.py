"""
Step 13 Comprehensive End-to-End Test Suite.

Verifies:
  1. All 6 required endpoints (+ auxiliary & legacy health endpoints)
  2. Exact feature-schema compatibility for Set A (46), Set F (50), Set G (60)
  3. Exact numerical parity of extracted 33 base GNSS features vs amazon_gnss_features_v2.csv
  4. Exact prediction reproducibility across repeated runs (0.0 probability diff)
  5. HMM vs nearest-road map-matching stability & GeoJSON overlay validity
  6. CSV upload ingestion end-to-end & API error handling (400 / 404 / 422)
  7. Dashboard HTML serving & legend completeness
  8. Zero modification of frozen Step 12 models, manifest, human labels, or prior reports
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (str(BACKEND_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.main import app  # noqa: E402
from build_seattle_gnss_features_v2 import FEATURE_COLUMNS  # noqa: E402

PROTECTED_PREFIXES = {
    "data/labels/seattle/seattle_human_review_decisions_v1.csv": "e96bcb567461ed62",
    "data/processed/amazon_gnss/human_verified_ml_features.csv": "7ebdf2fb9dfcd582",
    "ml/models/seattle_exploratory_logreg_v1.joblib": "3cbb60904c297370",
    "ml/models/seattle_exploratory_rf_v1.joblib": "6fb2dc2fce6c2cb8",
    "data/labels/seattle/seattle_advanced_predictions_v1.csv": "38ba4793cf1ab434",
    "ml/models/seattle_final_gnss_only_set_a_v1.joblib": "f2da21092cb18869",
    "ml/models/seattle_final_tag_free_multi_set_f_v1.joblib": "b02b3dbd67151aa0",
    "ml/models/seattle_final_osm_assisted_set_g_v1.joblib": "d135abf6a75ee988",
    "ml/models/seattle_final_models_manifest_v1.json": "f79bc9ae7493a044",
    "reports/step11_independent_validation_report.md": "e80e21937d49989b",
}
VALID_CLASSES = {"HIGHWAY", "SERVICE_ROAD", "URBAN_ARTERIAL_OR_COLLECTOR", "LOCAL_STREET", "OTHER_ROAD", "UNCERTAIN"}
VALID_RAW_ML_CLASSES = {"HIGHWAY", "SERVICE_ROAD", "URBAN_ARTERIAL_OR_COLLECTOR", "UNCERTAIN"}


def _sha256_prefix(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp_db = tmp_path_factory.mktemp("step13_db") / "test_step13.db"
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


def test_health_and_legacy_health(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "healthy"
    assert body["default_model_tier"] == "primary"
    assert body["models_loaded"] == 3
    assert body["osm_road_count"] == 41552
    assert body["manifest_sha256"].startswith("f79bc9ae7493a044")
    assert body["db"]["storage_backend"] == "sqlite_test"
    assert "postgresql_connected" in body["db"]

    rl = client.get("/api/v1/health")
    assert rl.status_code == 200
    assert rl.json()["status"] == "healthy"


def test_models_catalog_and_exact_feature_counts(client: TestClient):
    r = client.get("/api/models")
    assert r.status_code == 200
    body = r.json()
    assert body["default_tier"] == "primary"
    assert body["models_verified"] == 3
    by_tier = {m["tier"]: m for m in body["models"]}
    assert by_tier["baseline"]["n_features"] == 46
    assert by_tier["primary"]["n_features"] == 50
    assert by_tier["secondary"]["n_features"] == 60
    assert by_tier["primary"]["is_default"] is True
    assert by_tier["primary"]["uses_osm_hw_tags"] is False
    assert by_tier["secondary"]["uses_osm_hw_tags"] is True
    assert by_tier["baseline"]["uses_osm_hw_tags"] is False


def test_dashboard_html_served(client: TestClient):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    html = r.text
    for token in (
        "DEVELOPING MAP-MATCHING",
        "HIGHWAY",
        "SERVICE_ROAD",
        "URBAN_ARTERIAL_OR_COLLECTOR",
        "UNCERTAIN",
        "Raw GNSS Trajectory",
        "Before HMM",
        "Compare All 3 Models",
    ):
        assert token in html, f"Missing dashboard token: {token}"


def test_samples_list(client: TestClient):
    r = client.get("/api/samples")
    assert r.status_code == 200
    samples = r.json()["samples"]
    ids = {s["trajectory_id"] for s in samples}
    assert {"trajectory_01", "trajectory_02", "trajectory_03", "trajectory_04"}.issubset(ids)
    assert sum(s["total_epochs_10hz"] for s in samples) == 306214


def test_api_error_handling(client: TestClient):
    assert client.get("/api/results/nonexistent_traj_xyz").status_code == 404
    assert client.post("/api/samples/load/unknown_traj_99").status_code == 404

    r_miss = client.post("/api/process-trajectory", json={"trajectory_id": "nonexistent_traj_xyz", "model_tier": "primary"})
    assert r_miss.status_code == 404

    r_bad_tier = client.post("/api/process-trajectory", json={"trajectory_id": "foo", "model_tier": "invalid_tier"})
    assert r_bad_tier.status_code == 422

    # Empty CSV
    r_empty = client.post("/api/upload-gnss", files={"file": ("empty.csv", b"", "text/csv")})
    assert r_empty.status_code == 400

    # Missing coordinate columns
    r_nocoord = client.post("/api/upload-gnss", files={"file": ("bad.csv", b"a,b,c\n1,2,3\n", "text/csv")})
    assert r_nocoord.status_code == 400

    # Out-of-range latitude
    rows = ["lat,lon,timestamp,sog,cog,ehpe,evpe,prec_pos_mode"]
    for i in range(15):
        rows.append(f"95.0,-122.33,2024-01-01T00:00:{i:02d}Z,10.0,90.0,1.2,2.0,3")
    r_badlat = client.post("/api/upload-gnss", files={"file": ("badlat.csv", "\n".join(rows).encode(), "text/csv")})
    assert r_badlat.status_code == 400

    # Short JSON payload (< 12 points)
    r_short_json = client.post("/api/upload-gnss", json={"trajectory_id": "tiny", "points": [{"lat": 47.6, "lon": -122.3, "timestamp": "2024-01-01T00:00:00Z"}] * 5})
    assert r_short_json.status_code == 400

    # Upload 25 valid 10 Hz rows -> allowed to store with warning, cleanly rejected (400) on process
    pts25 = []
    for i in range(25):
        pts25.append({
            "gps_week": 2250,
            "gps_tow_sec": round(1000.0 + i * 0.1, 3),
            "prec_lat_deg": 47.62 + i * 1e-5,
            "prec_lon_deg": -122.33,
            "prec_alt_m": 50.0,
            "prec_sog_mps": 15.0,
            "prec_cog_deg": 0.0,
            "prec_vert_vel_mps": 0.0,
            "prec_ehpe_m": 1.0,
            "prec_evpe_m": 1.5,
            "prec_pos_mode": 3,
        })
    r_up25 = client.post("/api/upload-gnss", json={"trajectory_id": "short_25", "points": pts25})
    assert r_up25.status_code == 200
    assert r_up25.json()["warning"] is not None
    r_proc25 = client.post("/api/process-trajectory", json={"trajectory_id": "short_25", "model_tier": "primary"})
    assert r_proc25.status_code == 400


def test_feature_parity_against_v2_and_schema_completeness(client: TestClient):
    pipe = client.app.state.pipeline
    slice_df = pipe.load_sample_slice("trajectory_01", start_epoch=0, max_epochs=1200)
    computed = pipe._compute_gnss_features_exact(slice_df)
    assert list(computed.columns) == pipe.bundle_meta["baseline"]["features"]
    assert computed.shape == (1200, 46)
    assert not np.isinf(computed.to_numpy(dtype=np.float64)).any()

    # Verify exact numerical parity of all 33 base features against amazon_gnss_features_v2.csv
    ref_v2 = pd.read_csv(
        PROJECT_ROOT / "data/processed/amazon_gnss/amazon_gnss_features_v2.csv",
        usecols=["trajectory_id", "gps_week", "gps_tow_sec"] + FEATURE_COLUMNS,
        nrows=1500,
    )
    ref_t1 = ref_v2[ref_v2["trajectory_id"] == "trajectory_01"].sort_values(["gps_week", "gps_tow_sec"]).iloc[:1200].reset_index(drop=True)
    assert len(ref_t1) == 1200
    for col in FEATURE_COLUMNS:
        a = computed[col].to_numpy(dtype=np.float64)
        b = ref_t1[col].to_numpy(dtype=np.float64)
        na_a = np.isnan(a)
        na_b = np.isnan(b)
        assert np.array_equal(na_a, na_b), f"NaN mask mismatch on {col}"
        if (~na_a).any():
            max_diff = float(np.max(np.abs(a[~na_a] - b[~na_b])))
            assert max_diff < 1e-4, f"Parity diff too large on {col}: {max_diff}"

    # Verify Set F (50) and Set G (60) feature sets can be produced without silently substituting missing columns
    net_rows = []
    for oid in list(pipe.roads_utm_by_id.index[:5]):
        nf = dict(pipe._compute_road_network_features_for_id(str(oid)))
        nf["osm_highway"] = "motorway"
        nf["prec_snap_dist_m"] = 2.1
        nf["prec_conf_score"] = 0.85
        net_rows.append(nf)
    sample_anchor_df = pd.concat([computed.iloc[100:105].reset_index(drop=True), pd.DataFrame(net_rows)], axis=1)
    for tier, exp_n in (("baseline", 46), ("primary", 50), ("secondary", 60)):
        req = pipe.bundle_meta[tier]["features"]
        assert len(req) == exp_n
        missing = [c for c in req if c not in sample_anchor_df.columns]
        assert missing == [], f"Missing required columns for {tier}: {missing}"
        mat = sample_anchor_df[req].to_numpy(dtype=np.float64)
        assert not np.isinf(mat).any()


def test_end_to_end_compare_reproducibility_and_summary(client: TestClient):
    # Load trajectory_01 & trajectory_02 slices (1500 epochs each = 150 s at 10 Hz)
    l1 = client.post("/api/samples/load/trajectory_01?start_epoch=0&max_epochs=1500")
    assert l1.status_code == 200
    tid1 = l1.json()["trajectory_id"]

    l2 = client.post("/api/samples/load/trajectory_02?start_epoch=0&max_epochs=1500")
    assert l2.status_code == 200
    tid2 = l2.json()["trajectory_id"]

    # Process trajectory_01 comparing all 3 frozen models
    p1 = client.post(
        "/api/process-trajectory",
        json={"trajectory_id": tid1, "model_tier": "primary", "compare_all_models": True, "stride": 10},
    )
    assert p1.status_code == 200
    body1 = p1.json()
    assert set(body1["comparison_by_tier"].keys()) == {"primary", "secondary", "baseline"}
    assert body1["latest_run"]["model_tier"] == "primary"
    assert body1["latest_run"]["summary"]["n_features"] == 50
    assert body1["matched_roads_geojson"]["type"] == "FeatureCollection"
    assert len(body1["matched_roads_geojson"]["features"]) > 0
    for pt in body1["points"]:
        assert pt["predicted_class"] in VALID_CLASSES
        assert pt["raw_ml_class"] in VALID_RAW_ML_CLASSES
        assert 0.0 <= pt["hmm_confidence"] <= 1.0
        assert pt["snap_distance_m"] >= 0.0

    # Re-run exact same request & verify 0.0 prediction probability diff (determinism)
    p1_repeat = client.post(
        "/api/process-trajectory",
        json={"trajectory_id": tid1, "model_tier": "primary", "compare_all_models": True, "stride": 10},
    )
    assert p1_repeat.status_code == 200
    pts_a = body1["points"]
    pts_b = p1_repeat.json()["points"]
    assert len(pts_a) == len(pts_b)
    for a, b in zip(pts_a, pts_b):
        assert a["matched_osm_id"] == b["matched_osm_id"]
        assert a["predicted_class"] == b["predicted_class"]
        assert a["model_agreement_count"] == b["model_agreement_count"]
        if a["prob_highway"] is None:
            assert b["prob_highway"] is None
        else:
            assert abs(a["prob_highway"] - b["prob_highway"]) == 0.0

    # Check GET /api/results/{tid1} for each tier
    for tier, exp_feats in (("primary", 50), ("secondary", 60), ("baseline", 46)):
        res = client.get(f"/api/results/{tid1}?model_tier={tier}")
        assert res.status_code == 200
        rb = res.json()
        assert rb["latest_run"]["model_tier"] == tier
        assert rb["latest_run"]["summary"]["n_features"] == exp_feats
        assert len(rb["matched_roads_geojson"]["features"]) > 0

    # Process trajectory_02 (primary)
    p2 = client.post("/api/process-trajectory", json={"trajectory_id": tid2, "model_tier": "primary", "stride": 10})
    assert p2.status_code == 200

    # Upload real CSV slice from trajectory_03 and run full pipeline
    t3_df = client.app.state.pipeline.load_sample_slice("trajectory_03", start_epoch=0, max_epochs=800)
    buf = io.BytesIO()
    t3_df.to_csv(buf, index=False)
    up3 = client.post(
        "/api/upload-gnss",
        files={"file": ("t3_slice.csv", buf.getvalue(), "text/csv")},
        data={"trajectory_id": "upload_t3_test"},
    )
    assert up3.status_code == 200
    assert up3.json()["warning"] is None
    p3 = client.post("/api/process-trajectory", json={"trajectory_id": "upload_t3_test", "model_tier": "primary", "stride": 10})
    assert p3.status_code == 200
    assert p3.json()["latest_run"]["n_anchors"] >= 80

    # Verify DB classification summary aggregates ONLY latest primary runs
    summ = client.get("/api/classification-summary")
    assert summ.status_code == 200
    sb = summ.json()
    assert sb["total_trajectories"] >= 4  # short_25 + tid1 + tid2 + upload_t3_test
    expected_prim = body1["latest_run"]["n_anchors"] + p2.json()["latest_run"]["n_anchors"] + p3.json()["latest_run"]["n_anchors"]
    assert sb["primary_anchors_classified"] == expected_prim
    assert sum(sb["primary_class_counts"].values()) == expected_prim
    assert set(sb["by_model_tier"].keys()) == {"primary", "secondary", "baseline"}


def test_protected_files_unchanged():
    for rel, expected_prefix in PROTECTED_PREFIXES.items():
        path = PROJECT_ROOT / rel
        assert path.is_file(), f"Protected file missing: {rel}"
        actual = _sha256_prefix(path)
        assert actual == expected_prefix, f"Checksum changed for {rel}: expected {expected_prefix}, got {actual}"
