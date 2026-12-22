-- PostgreSQL 18 schema for GNSS Map-Matching & AI Classification Application (Steps 13 & 15).
-- Standard PostgreSQL compatible (no mandatory PostGIS binary extension required).
-- Run as the schema owner via step16_setup.psql. The runtime role has no DDL rights.

CREATE TABLE IF NOT EXISTS gnss_trajectories (
    trajectory_id       VARCHAR(128) PRIMARY KEY,
    filename            VARCHAR(255) NOT NULL,
    source_type         VARCHAR(64)  NOT NULL,
    uploaded_at         TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    point_count         INTEGER      NOT NULL,
    anchor_count        INTEGER      NOT NULL DEFAULT 0,
    duration_sec        DOUBLE PRECISION,
    bbox_json           JSONB,
    error_stats_json    JSONB,
    raw_points_json     JSONB        NOT NULL,
    is_processed        BOOLEAN      NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS gnss_processing_runs (
    run_id                  VARCHAR(128) PRIMARY KEY,
    trajectory_id           VARCHAR(128) NOT NULL REFERENCES gnss_trajectories(trajectory_id) ON DELETE CASCADE,
    model_tier              VARCHAR(32)  NOT NULL,
    model_name              VARCHAR(128) NOT NULL,
    manifest_sha256         VARCHAR(64)  NOT NULL,
    bundle_sha256           VARCHAR(64)  NOT NULL,
    processed_at            TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    n_epochs                INTEGER      NOT NULL,
    n_anchors               INTEGER      NOT NULL,
    road_switches_nearest   INTEGER      NOT NULL,
    road_switches_hmm       INTEGER      NOT NULL,
    switch_reduction_pct    DOUBLE PRECISION NOT NULL,
    mean_ehpe_m             DOUBLE PRECISION,
    mean_nearest_snap_m     DOUBLE PRECISION,
    mean_hmm_snap_m         DOUBLE PRECISION,
    mean_hmm_conf           DOUBLE PRECISION,
    class_counts_json       JSONB        NOT NULL,
    summary_json            JSONB        NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_trajectory ON gnss_processing_runs(trajectory_id);

CREATE TABLE IF NOT EXISTS gnss_classification_points (
    id                           BIGSERIAL PRIMARY KEY,
    run_id                       VARCHAR(128) NOT NULL REFERENCES gnss_processing_runs(run_id) ON DELETE CASCADE,
    trajectory_id                VARCHAR(128) NOT NULL REFERENCES gnss_trajectories(trajectory_id) ON DELETE CASCADE,
    epoch_idx                    INTEGER      NOT NULL,
    gps_week                     INTEGER      NOT NULL,
    gps_tow_sec                  DOUBLE PRECISION NOT NULL,
    lat_deg                      DOUBLE PRECISION NOT NULL,
    lon_deg                      DOUBLE PRECISION NOT NULL,
    sog_mps                      DOUBLE PRECISION,
    cog_deg                      DOUBLE PRECISION,
    ehpe_m                       DOUBLE PRECISION,
    evpe_m                       DOUBLE PRECISION,
    nearest_osm_id               VARCHAR(64),
    nearest_highway              VARCHAR(64),
    nearest_snap_dist_m          DOUBLE PRECISION,
    matched_osm_id               VARCHAR(64),
    matched_highway              VARCHAR(64),
    matched_name                 TEXT,
    snap_distance_m              DOUBLE PRECISION,
    hmm_confidence               DOUBLE PRECISION,
    ambiguity_margin_m           DOUBLE PRECISION,
    raw_ml_class                 VARCHAR(48),
    predicted_class              VARCHAR(48)  NOT NULL,
    prob_highway                 DOUBLE PRECISION,
    prob_service_road            DOUBLE PRECISION,
    model_agreement_count        INTEGER      NOT NULL,
    confidence_level             VARCHAR(32)  NOT NULL,
    missing_feature_count        INTEGER      NOT NULL,
    expected_gated_missing_count INTEGER      NOT NULL DEFAULT 0,
    unexpected_missing_count     INTEGER      NOT NULL DEFAULT 0,
    missingness_status           VARCHAR(32)  NOT NULL DEFAULT 'legacy_step12',
    abstention_reason            TEXT
);

-- Idempotent additive migrations for existing Step 13 PostgreSQL deployments
ALTER TABLE gnss_classification_points ADD COLUMN IF NOT EXISTS raw_ml_class VARCHAR(48);
ALTER TABLE gnss_classification_points ADD COLUMN IF NOT EXISTS expected_gated_missing_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE gnss_classification_points ADD COLUMN IF NOT EXISTS unexpected_missing_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE gnss_classification_points ADD COLUMN IF NOT EXISTS missingness_status VARCHAR(32) NOT NULL DEFAULT 'legacy_step12';

CREATE INDEX IF NOT EXISTS idx_cls_pts_run ON gnss_classification_points(run_id);
CREATE INDEX IF NOT EXISTS idx_cls_pts_traj ON gnss_classification_points(trajectory_id);
CREATE UNIQUE INDEX IF NOT EXISTS uq_gnss_run_epoch ON gnss_classification_points(run_id, epoch_idx);
