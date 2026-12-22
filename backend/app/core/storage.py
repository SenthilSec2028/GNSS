"""PostgreSQL primary storage. SQLite is isolated and enabled explicitly at startup."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    desc,
    func,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import PROJECT_ROOT, settings

DOCUMENT = JSON().with_variant(JSONB(), "postgresql")
PROTECTED_SQLITE = tuple(PROJECT_ROOT / "data/runtime" / name for name in
                         ("gnss_app_local.db", "step14_full_validation.db"))


class AppBase(DeclarativeBase):
    """Declarative base for Step 13 application persistence tables."""


class TrajectoryRecord(AppBase):
    __tablename__ = "gnss_trajectories"

    trajectory_id = Column(String(128), primary_key=True)
    filename = Column(String(255), nullable=False)
    source_type = Column(String(64), nullable=False)
    uploaded_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    point_count = Column(Integer, nullable=False)
    anchor_count = Column(Integer, default=0, nullable=False)
    duration_sec = Column(Float, nullable=True)
    bbox_json = Column(DOCUMENT, nullable=True)
    error_stats_json = Column(DOCUMENT, nullable=True)
    raw_points_json = Column(DOCUMENT, nullable=False)
    is_processed = Column(Boolean, default=False, nullable=False)


class ProcessingRunRecord(AppBase):
    __tablename__ = "gnss_processing_runs"

    run_id = Column(String(128), primary_key=True)
    trajectory_id = Column(String(128), ForeignKey("gnss_trajectories.trajectory_id", ondelete="CASCADE"), index=True, nullable=False)
    model_tier = Column(String(32), nullable=False)
    model_name = Column(String(128), nullable=False)
    manifest_sha256 = Column(String(64), nullable=False)
    bundle_sha256 = Column(String(64), nullable=False)
    processed_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    n_epochs = Column(Integer, nullable=False)
    n_anchors = Column(Integer, nullable=False)
    road_switches_nearest = Column(Integer, nullable=False)
    road_switches_hmm = Column(Integer, nullable=False)
    switch_reduction_pct = Column(Float, nullable=False)
    mean_ehpe_m = Column(Float, nullable=True)
    mean_nearest_snap_m = Column(Float, nullable=True)
    mean_hmm_snap_m = Column(Float, nullable=True)
    mean_hmm_conf = Column(Float, nullable=True)
    class_counts_json = Column(DOCUMENT, nullable=False)
    summary_json = Column(DOCUMENT, nullable=False)


class ClassificationPointRecord(AppBase):
    __tablename__ = "gnss_classification_points"

    __table_args__ = (UniqueConstraint("run_id", "epoch_idx", name="uq_gnss_run_epoch"),)

    id = Column(Integer().with_variant(BigInteger(), "postgresql"), primary_key=True, autoincrement=True)
    run_id = Column(String(128), ForeignKey("gnss_processing_runs.run_id", ondelete="CASCADE"), index=True, nullable=False)
    trajectory_id = Column(String(128), ForeignKey("gnss_trajectories.trajectory_id", ondelete="CASCADE"), index=True, nullable=False)
    epoch_idx = Column(Integer, nullable=False)
    gps_week = Column(Integer, nullable=False)
    gps_tow_sec = Column(Float, nullable=False)
    lat_deg = Column(Float, nullable=False)
    lon_deg = Column(Float, nullable=False)
    sog_mps = Column(Float, nullable=True)
    cog_deg = Column(Float, nullable=True)
    ehpe_m = Column(Float, nullable=True)
    evpe_m = Column(Float, nullable=True)
    nearest_osm_id = Column(String(64), nullable=True)
    nearest_highway = Column(String(64), nullable=True)
    nearest_snap_dist_m = Column(Float, nullable=True)
    matched_osm_id = Column(String(64), nullable=True)
    matched_highway = Column(String(64), nullable=True)
    matched_name = Column(Text, nullable=True)
    snap_distance_m = Column(Float, nullable=True)
    hmm_confidence = Column(Float, nullable=True)
    ambiguity_margin_m = Column(Float, nullable=True)
    raw_ml_class = Column(String(48), nullable=True)
    predicted_class = Column(String(48), nullable=False)
    prob_highway = Column(Float, nullable=True)
    prob_service_road = Column(Float, nullable=True)
    model_agreement_count = Column(Integer, nullable=False)
    confidence_level = Column(String(32), nullable=False)
    missing_feature_count = Column(Integer, nullable=False)
    expected_gated_missing_count = Column(Integer, default=0, nullable=False)
    unexpected_missing_count = Column(Integer, default=0, nullable=False)
    missingness_status = Column(String(32), default="legacy_step12", nullable=False)
    abstention_reason = Column(Text, nullable=True)


ALL_DISPLAY_KEYS = (
    "HIGHWAY",
    "SERVICE_ROAD",
    "URBAN_ARTERIAL_OR_COLLECTOR",
    "LOCAL_STREET",
    "OTHER_ROAD",
    "UNCERTAIN",
)


class AppRepository:
    """Thread-safe repository supporting PostgreSQL primary + explicit SQLite fallback."""

    def __init__(self, override_sqlite_path: Path | None = None) -> None:
        self.postgresql_connected = False
        self.connection_note = ""
        if override_sqlite_path is not None:
            self._open_sqlite(override_sqlite_path, "sqlite_test")
        elif not settings.POSTGRES_PASSWORD:
            self._fallback("PostgreSQL credentials missing")
        else:
            engine = create_engine(
                settings.SYNC_POSTGRES_URL, pool_pre_ping=True, hide_parameters=True,
                connect_args={"connect_timeout": 3},
            )
            try:
                with engine.connect() as conn:
                    # Only the administrator applies DDL. Check column compatibility as the app.
                    for table in AppBase.metadata.sorted_tables:
                        conn.execute(select(table).limit(0))
            except SQLAlchemyError:
                engine.dispose()
                self._fallback("PostgreSQL connection or schema check failed")
            else:
                self.engine = engine
                self.postgresql_connected = True
                self.storage_backend = "postgresql"
                self.connection_note = "PostgreSQL connection and schema verified."
                self.raw_cache_dir = PROJECT_ROOT / "data/runtime/postgresql/trajectories"

        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, expire_on_commit=False)

    def _fallback(self, reason: str) -> None:
        if not settings.ALLOW_SQLITE_FALLBACK:
            raise RuntimeError(f"{reason}. SQLite fallback is disabled.") from None
        path = Path(settings.SQLITE_FALLBACK_PATH)
        self._open_sqlite(PROJECT_ROOT / path, "sqlite_fallback")
        self.connection_note = f"{reason}. Explicit SQLite fallback enabled."

    def _open_sqlite(self, path: Path, backend: str) -> None:
        path = path.resolve()
        if any(path == p.resolve() or (path.exists() and p.exists() and path.samefile(p))
               for p in PROTECTED_SQLITE):
            raise ValueError("Protected SQLite files cannot be used for writable application storage.")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(
            URL.create("sqlite", database=str(path)), hide_parameters=True,
            connect_args={"check_same_thread": False},
        )

        @event.listens_for(self.engine, "connect")
        def enable_foreign_keys(dbapi_conn, _):
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

        self.storage_backend = backend
        self.connection_note = "Isolated SQLite test database."
        self.raw_cache_dir = path.parent / (path.stem + "_trajectories")
        AppBase.metadata.create_all(self.engine)

    def close(self) -> None:
        self.engine.dispose()

    def save_raw_csv_cache(self, trajectory_id: str, df_bytes: bytes) -> str:
        """Persist large (>15k epoch) raw trajectories as compact CSV outside SQLite/PG JSON."""
        self.raw_cache_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.raw_cache_dir / f"{trajectory_id}.csv"
        out_path.write_bytes(df_bytes)
        return out_path.as_posix()

    def db_status(self) -> dict[str, Any]:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            available = True
        except SQLAlchemyError:
            available = False
        self.postgresql_connected = available and self.storage_backend == "postgresql"
        return {
            "storage_backend": self.storage_backend,
            "postgresql_connected": self.postgresql_connected,
            "connection_note": self.connection_note if available else "Storage unavailable.",
            "available": available,
        }

    def upsert_trajectory(
        self,
        trajectory_id: str,
        filename: str,
        source_type: str,
        point_count: int,
        anchor_count: int,
        duration_sec: float | None,
        bbox: dict[str, float] | None,
        error_stats: dict[str, Any],
        raw_points: list[dict[str, Any]],
    ) -> dict[str, Any]:
        assert self.SessionLocal is not None
        with self.SessionLocal() as session:
            existing = session.get(TrajectoryRecord, trajectory_id)
            if existing is None:
                rec = TrajectoryRecord(
                    trajectory_id=trajectory_id,
                    filename=filename,
                    source_type=source_type,
                    point_count=point_count,
                    anchor_count=anchor_count,
                    duration_sec=duration_sec,
                    bbox_json=bbox,
                    error_stats_json=error_stats,
                    raw_points_json=raw_points,
                    is_processed=False,
                )
                session.add(rec)
            else:
                existing.filename = filename
                existing.source_type = source_type
                existing.uploaded_at = datetime.now(timezone.utc)
                existing.point_count = point_count
                existing.anchor_count = anchor_count
                existing.duration_sec = duration_sec
                existing.bbox_json = bbox
                existing.error_stats_json = error_stats
                existing.raw_points_json = raw_points
            session.commit()
        return {
            "trajectory_id": trajectory_id,
            "filename": filename,
            "source_type": source_type,
            "point_count": point_count,
            "anchor_count": anchor_count,
            "duration_sec": duration_sec,
            "bbox": bbox,
            "error_stats": error_stats,
        }

    def get_trajectory(self, trajectory_id: str) -> dict[str, Any] | None:
        assert self.SessionLocal is not None
        with self.SessionLocal() as session:
            rec = session.get(TrajectoryRecord, trajectory_id)
            if rec is None:
                return None
            return {
                "trajectory_id": rec.trajectory_id,
                "filename": rec.filename,
                "source_type": rec.source_type,
                "uploaded_at": rec.uploaded_at.isoformat(),
                "point_count": rec.point_count,
                "anchor_count": rec.anchor_count,
                "duration_sec": rec.duration_sec,
                "bbox": rec.bbox_json,
                "error_stats": rec.error_stats_json,
                "raw_points": rec.raw_points_json,
                "is_processed": rec.is_processed,
            }

    def list_trajectories(self) -> list[dict[str, Any]]:
        assert self.SessionLocal is not None
        with self.SessionLocal() as session:
            rows = session.execute(select(TrajectoryRecord).order_by(desc(TrajectoryRecord.uploaded_at))).scalars().all()
            return [
                {
                    "trajectory_id": r.trajectory_id,
                    "filename": r.filename,
                    "source_type": r.source_type,
                    "uploaded_at": r.uploaded_at.isoformat(),
                    "point_count": r.point_count,
                    "anchor_count": r.anchor_count,
                    "duration_sec": r.duration_sec,
                    "is_processed": r.is_processed,
                }
                for r in rows
            ]

    def save_run(self, run_meta: dict[str, Any], point_rows: list[dict[str, Any]], batch_size: int = 1000) -> None:
        assert self.SessionLocal is not None
        self.save_runs([(run_meta, point_rows)], batch_size)

    def save_runs(self, runs, batch_size: int = 1000) -> None:
        """Commit all tiers, their points and processed flags together, or none of them."""
        with self.SessionLocal.begin() as session:
            for meta, rows in runs:
                self._write_run(session, meta, rows, max(1, batch_size))

    @staticmethod
    def _write_run(session: Session, run_meta: dict[str, Any],
                   point_rows: list[dict[str, Any]], step: int) -> None:
        tid = run_meta["trajectory_id"]
        if len(point_rows) != run_meta["n_anchors"] or any(p["trajectory_id"] != tid for p in point_rows):
            raise ValueError("Point count or trajectory does not match the processing run.")
        traj = session.get(TrajectoryRecord, tid, with_for_update=True)
        if traj is None:
            raise ValueError("Missing trajectory for processing run.")
        old = session.get(ProcessingRunRecord, run_meta["run_id"])
        if old is not None and old.trajectory_id != tid:
            raise ValueError("Run ID belongs to a different trajectory.")
        if old is not None:
            session.query(ClassificationPointRecord).filter_by(run_id=run_meta["run_id"]).delete()
            session.delete(old)
            session.flush()

        rec = ProcessingRunRecord(**run_meta)
        session.add(rec)
        session.flush()

        for start in range(0, len(point_rows), step):
            batch = [ClassificationPointRecord(run_id=run_meta["run_id"], **p) for p in point_rows[start : start + step]]
            session.add_all(batch)
            session.flush()
        traj.is_processed = True

    def get_latest_results(self, trajectory_id: str, model_tier: str | None = None) -> dict[str, Any] | None:
        assert self.SessionLocal is not None
        with self.SessionLocal() as session:
            traj = session.get(TrajectoryRecord, trajectory_id)
            if traj is None:
                return None

            q = select(ProcessingRunRecord).where(ProcessingRunRecord.trajectory_id == trajectory_id)
            if model_tier:
                q = q.where(ProcessingRunRecord.model_tier == model_tier)
            runs = session.execute(q.order_by(desc(ProcessingRunRecord.processed_at))).scalars().all()

            all_runs = session.execute(
                select(ProcessingRunRecord)
                .where(ProcessingRunRecord.trajectory_id == trajectory_id)
                .order_by(desc(ProcessingRunRecord.processed_at))
            ).scalars().all()

            # Latest run per model_tier for side-by-side model comparison
            latest_by_tier: dict[str, dict[str, Any]] = {}
            for r in all_runs:
                if r.model_tier not in latest_by_tier:
                    latest_by_tier[r.model_tier] = {
                        "run_id": r.run_id,
                        "model_tier": r.model_tier,
                        "model_name": r.model_name,
                        "processed_at": r.processed_at.isoformat(),
                        "n_anchors": r.n_anchors,
                        "class_counts": r.class_counts_json,
                        "road_switches_nearest": r.road_switches_nearest,
                        "road_switches_hmm": r.road_switches_hmm,
                        "switch_reduction_pct": r.switch_reduction_pct,
                        "mean_hmm_snap_m": r.mean_hmm_snap_m,
                        "mean_hmm_conf": r.mean_hmm_conf,
                    }

            if not runs:
                return {
                    "trajectory_id": traj.trajectory_id,
                    "filename": traj.filename,
                    "is_processed": False,
                    "point_count": traj.point_count,
                    "bbox": traj.bbox_json,
                    "error_stats": traj.error_stats_json,
                    "latest_run": None,
                    "runs_by_tier": latest_by_tier,
                    "points": [],
                    "raw_points": traj.raw_points_json,
                }

            chosen = runs[0]
            pts = session.execute(
                select(ClassificationPointRecord)
                .where(ClassificationPointRecord.run_id == chosen.run_id)
                .order_by(ClassificationPointRecord.epoch_idx)
            ).scalars().all()

            return {
                "trajectory_id": traj.trajectory_id,
                "filename": traj.filename,
                "is_processed": True,
                "point_count": traj.point_count,
                "bbox": traj.bbox_json,
                "error_stats": traj.error_stats_json,
                "latest_run": {
                    "run_id": chosen.run_id,
                    "model_tier": chosen.model_tier,
                    "model_name": chosen.model_name,
                    "manifest_sha256": chosen.manifest_sha256,
                    "bundle_sha256": chosen.bundle_sha256,
                    "processed_at": chosen.processed_at.isoformat(),
                    "n_epochs": chosen.n_epochs,
                    "n_anchors": chosen.n_anchors,
                    "road_switches_nearest": chosen.road_switches_nearest,
                    "road_switches_hmm": chosen.road_switches_hmm,
                    "switch_reduction_pct": chosen.switch_reduction_pct,
                    "mean_ehpe_m": chosen.mean_ehpe_m,
                    "mean_nearest_snap_m": chosen.mean_nearest_snap_m,
                    "mean_hmm_snap_m": chosen.mean_hmm_snap_m,
                    "mean_hmm_conf": chosen.mean_hmm_conf,
                    "class_counts": chosen.class_counts_json,
                    "summary": chosen.summary_json,
                },
                "runs_by_tier": latest_by_tier,
                "points": [
                    {
                        "epoch_idx": p.epoch_idx,
                        "gps_week": p.gps_week,
                        "gps_tow_sec": p.gps_tow_sec,
                        "lat_deg": p.lat_deg,
                        "lon_deg": p.lon_deg,
                        "sog_mps": p.sog_mps,
                        "cog_deg": p.cog_deg,
                        "ehpe_m": p.ehpe_m,
                        "evpe_m": p.evpe_m,
                        "nearest_osm_id": p.nearest_osm_id,
                        "nearest_highway": p.nearest_highway,
                        "nearest_snap_dist_m": p.nearest_snap_dist_m,
                        "matched_osm_id": p.matched_osm_id,
                        "matched_highway": p.matched_highway,
                        "matched_name": p.matched_name,
                        "snap_distance_m": p.snap_distance_m,
                        "hmm_confidence": p.hmm_confidence,
                        "ambiguity_margin_m": p.ambiguity_margin_m,
                        "raw_ml_class": p.raw_ml_class or p.predicted_class,
                        "predicted_class": p.predicted_class,
                        "prob_highway": p.prob_highway,
                        "prob_service_road": p.prob_service_road,
                        "model_agreement_count": p.model_agreement_count,
                        "confidence_level": p.confidence_level,
                        "missing_feature_count": p.missing_feature_count,
                        "expected_gated_missing_count": p.expected_gated_missing_count,
                        "unexpected_missing_count": p.unexpected_missing_count,
                        "missingness_status": p.missingness_status,
                        "abstention_reason": p.abstention_reason,
                    }
                    for p in pts
                ],
                "raw_points": traj.raw_points_json,
            }

    def get_classification_summary(self) -> dict[str, Any]:
        assert self.SessionLocal is not None
        with self.SessionLocal() as session:
            n_trajs = int(session.execute(select(func.count(TrajectoryRecord.trajectory_id))).scalar() or 0)
            runs = session.execute(select(ProcessingRunRecord).order_by(desc(ProcessingRunRecord.processed_at))).scalars().all()
            totals = {k: 0 for k in ALL_DISPLAY_KEYS}
            by_tier: dict[str, dict[str, Any]] = {}
            total_sw_near = 0
            total_sw_hmm = 0
            ehpe_wsum, near_wsum, hmm_wsum, conf_wsum = 0.0, 0.0, 0.0, 0.0
            ehpe_w, near_w, hmm_w, conf_w = 0, 0, 0, 0
            total_anchors = 0

            # Aggregate using latest run per (trajectory_id, model_tier)
            seen_pair: set[tuple[str, str]] = set()
            primary_runs: list[ProcessingRunRecord] = []
            for r in runs:
                pair = (r.trajectory_id, r.model_tier)
                if pair in seen_pair:
                    continue
                seen_pair.add(pair)
                cc = r.class_counts_json or {}
                bt = by_tier.setdefault(
                    r.model_tier,
                    {"model_name": r.model_name, "runs": 0, "anchors": 0, "class_counts": {k: 0 for k in ALL_DISPLAY_KEYS}},
                )
                bt["runs"] += 1
                bt["anchors"] += int(r.n_anchors)
                for k in ALL_DISPLAY_KEYS:
                    bt["class_counts"][k] = bt["class_counts"].get(k, 0) + int(cc.get(k, 0))
                if r.model_tier == settings.DEFAULT_MODEL_TIER:
                    primary_runs.append(r)

            for r in primary_runs:
                cc = r.class_counts_json or {}
                n_a = int(r.n_anchors)
                total_anchors += n_a
                total_sw_near += int(r.road_switches_nearest)
                total_sw_hmm += int(r.road_switches_hmm)
                for k in ALL_DISPLAY_KEYS:
                    totals[k] += int(cc.get(k, 0))
                if r.mean_ehpe_m is not None:
                    ehpe_wsum += r.mean_ehpe_m * n_a
                    ehpe_w += n_a
                if r.mean_nearest_snap_m is not None:
                    near_wsum += r.mean_nearest_snap_m * n_a
                    near_w += n_a
                if r.mean_hmm_snap_m is not None:
                    hmm_wsum += r.mean_hmm_snap_m * n_a
                    hmm_w += n_a
                if r.mean_hmm_conf is not None:
                    conf_wsum += r.mean_hmm_conf * n_a
                    conf_w += n_a

            sw_red = (100.0 * (total_sw_near - total_sw_hmm) / total_sw_near) if total_sw_near > 0 else 0.0
            return {
                "storage_backend": self.storage_backend,
                "postgresql_connected": self.postgresql_connected,
                "total_trajectories": n_trajs,
                "total_unique_runs": len(seen_pair),
                "primary_anchors_classified": total_anchors,
                "primary_class_counts": totals,
                "road_switches_nearest_total": total_sw_near,
                "road_switches_hmm_total": total_sw_hmm,
                "switch_reduction_pct": round(sw_red, 2),
                "mean_ehpe_m": round(ehpe_wsum / ehpe_w, 3) if ehpe_w else None,
                "mean_nearest_snap_m": round(near_wsum / near_w, 3) if near_w else None,
                "mean_hmm_snap_m": round(hmm_wsum / hmm_w, 3) if hmm_w else None,
                "mean_hmm_conf": round(conf_wsum / conf_w, 4) if conf_w else None,
                "by_model_tier": by_tier,
                "note": "Primary totals reflect anchor-weighted latest Tag-Free Multi (Set F) runs; model predictions are exploratory prototype outputs, not verified ground truth.",
            }
