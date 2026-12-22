"""
GNSS Map-Matching & Frozen Step 12 AI Classification — FastAPI Backend (Step 13).

Official Project Title:
    DEVELOPING MAP-MATCHING: AI-ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD

Required Step 13 endpoints:
    GET  /health
    GET  /api/models
    POST /api/upload-gnss
    POST /api/process-trajectory
    GET  /api/results/{trajectory_id}
    GET  /api/classification-summary

Auxiliary dashboard & compatibility endpoints:
    GET  /                              Dark-themed interactive web dashboard
    GET  /api/samples                   List Amazon Precision GNSS Seattle trajectories
    POST /api/samples/load/{traj_id}    Load a slice of an existing sample into DB
    GET  /api/trajectories              List stored trajectories
    GET  /api/v1/health                 Backward-compatible health endpoint

Run with:
    uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from collections import Counter
from contextlib import asynccontextmanager
import math
import os
from pathlib import Path
import re
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from app.api.routes import health as legacy_health
from app.config import PROJECT_ROOT, settings
from app.core.storage import AppRepository
from app.services.pipeline_service import (
    IntegratedGNSSPipeline,
    MAX_SAMPLE_EPOCHS,
)

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB safety cap
LARGE_TRAJ_JSON_THRESHOLD = 15_000   # Store full raw CSV on disk above 15k epochs to keep DB compact
CLASS_TIE_PRIORITY = {
    "UNCERTAIN": 6,
    "SERVICE_ROAD": 5,
    "LOCAL_STREET": 4,
    "OTHER_ROAD": 3,
    "URBAN_ARTERIAL_OR_COLLECTOR": 2,
    "HIGHWAY": 1,
}
RAW_POINT_COLS = [
    "trajectory_id",
    "gps_week",
    "gps_tow_sec",
    "prec_lat_deg",
    "prec_lon_deg",
    "prec_alt_m",
    "prec_sog_mps",
    "prec_cog_deg",
    "prec_vert_vel_mps",
    "prec_ehpe_m",
    "prec_evpe_m",
    "prec_pos_mode",
]


class ProcessTrajectoryRequest(BaseModel):
    trajectory_id: str = Field(..., min_length=1, max_length=128)
    model_tier: Literal["primary", "secondary", "baseline"] = "primary"
    compare_all_models: bool = False
    stride: int = Field(default=10, ge=1, le=50)


def _sanitize_trajectory_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", raw.strip()).strip("._-")
    if not cleaned:
        return "uploaded_trajectory"
    return cleaned[:100]


def _df_to_json_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert standardized trajectory DataFrame into JSON-safe records (no NaN/Inf)."""
    cols = [c for c in RAW_POINT_COLS if c in df.columns]
    records: list[dict[str, Any]] = []
    for row in df[cols].to_dict(orient="records"):
        clean: dict[str, Any] = {}
        for k, v in row.items():
            if v is None:
                clean[k] = None
            elif isinstance(v, (np.integer, int)):
                clean[k] = int(v)
            elif isinstance(v, (np.floating, float)):
                fv = float(v)
                clean[k] = None if (math.isnan(fv) or math.isinf(fv)) else fv
            else:
                clean[k] = v
        records.append(clean)
    return records


def _aggregate_class_by_osm(points: list[dict[str, Any]]) -> dict[str, str]:
    """Conservative majority class per matched OSM road (ties break toward UNCERTAIN)."""
    buckets: dict[str, Counter[str]] = {}
    for p in points:
        oid = p.get("matched_osm_id")
        if not oid:
            continue
        cls = str(p.get("predicted_class") or "UNCERTAIN")
        buckets.setdefault(str(oid), Counter())[cls] += 1
    out: dict[str, str] = {}
    for oid, cnt in buckets.items():
        best_cls = max(cnt.items(), key=lambda kv: (kv[1], CLASS_TIE_PRIORITY.get(kv[0], 0)))[0]
        out[oid] = best_cls
    return out


def _decimate_raw_points_for_map(raw_points: list[dict[str, Any]], max_map_points: int = 1200) -> list[dict[str, Any]]:
    if len(raw_points) <= max_map_points:
        return [
            {
                "lat_deg": p["prec_lat_deg"],
                "lon_deg": p["prec_lon_deg"],
                "gps_tow_sec": p.get("gps_tow_sec"),
                "ehpe_m": p.get("prec_ehpe_m"),
            }
            for p in raw_points
        ]
    step = max(1, math.ceil(len(raw_points) / max_map_points))
    idxs = list(range(0, len(raw_points), step))
    if idxs[-1] != len(raw_points) - 1:
        idxs.append(len(raw_points) - 1)
    return [
        {
            "lat_deg": raw_points[i]["prec_lat_deg"],
            "lon_deg": raw_points[i]["prec_lon_deg"],
            "gps_tow_sec": raw_points[i].get("gps_tow_sec"),
            "ehpe_m": raw_points[i].get("prec_ehpe_m"),
        }
        for i in idxs
    ]


def _get_repo(request: Request) -> AppRepository:
    repo = getattr(request.app.state, "repo", None)
    if repo is None:
        raise HTTPException(status_code=503, detail="Database repository not initialized.")
    return repo


def _get_pipeline(request: Request) -> IntegratedGNSSPipeline:
    pipe = getattr(request.app.state, "pipeline", None)
    if pipe is None:
        raise HTTPException(status_code=503, detail="GNSS/ML pipeline not initialized.")
    return pipe


@asynccontextmanager
async def lifespan(app: FastAPI):
    override_env = os.getenv("GNSS_TEST_SQLITE_PATH", "").strip()
    override_path = Path(override_env) if override_env else None
    app.state.repo = AppRepository(override_sqlite_path=override_path)
    try:
        app.state.pipeline = IntegratedGNSSPipeline()
        db_info = app.state.repo.db_status()
        print(
            f"[Step 16] Started {settings.APP_NAME} v{settings.APP_VERSION} | "
            f"db={db_info['storage_backend']} (pg={db_info['postgresql_connected']}) | "
            f"models={len(app.state.pipeline.bundles)} SHA-256 verified | "
            f"osm_roads={app.state.pipeline.osm_road_count}"
        )
        yield
    finally:
        app.state.repo.close()



app = FastAPI(
    title="GNSS Map-Matching & AI Road Classification API",
    description=settings.APP_TITLE,
    version=settings.APP_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(legacy_health.router, prefix="/api/v1", tags=["Legacy Health"])


@app.get("/", include_in_schema=False)
async def serve_dashboard():
    if not STATIC_INDEX.is_file():
        return HTMLResponse("<h1>Dashboard asset missing</h1>", status_code=500)
    return FileResponse(STATIC_INDEX, media_type="text/html; charset=utf-8")


@app.get("/health", tags=["System"])
async def get_health(request: Request) -> dict[str, Any]:
    repo = _get_repo(request)
    pipe = _get_pipeline(request)
    db = repo.db_status()
    return {
        "status": "healthy" if db["available"] else "degraded",
        "service": settings.APP_NAME,
        "app_title": settings.APP_TITLE,
        "version": settings.APP_VERSION,
        "default_model_tier": settings.DEFAULT_MODEL_TIER,
        "models_loaded": len(pipe.bundles),
        "manifest_sha256": pipe.manifest_sha256,
        "osm_road_count": pipe.osm_road_count,
        "db": db,
    }


@app.get("/api/models", tags=["Models"])
async def get_models(request: Request) -> dict[str, Any]:
    pipe = _get_pipeline(request)
    return pipe.model_catalog()


@app.get("/api/samples", tags=["Samples"])
async def list_samples(request: Request) -> dict[str, Any]:
    pipe = _get_pipeline(request)
    return {"samples": pipe.list_sample_trajectories()}


def _persist_trajectory_df(
    repo: AppRepository,
    trajectory_id: str,
    filename: str,
    source_type: str,
    std_df: pd.DataFrame,
    error_stats: dict[str, Any],
) -> dict[str, Any]:
    """
    Persist standardized trajectory metadata and raw epochs.
    For small/medium trajectories (<= 15,000 epochs), stores full epochs in `raw_points_json`.
    For large trajectories (> 15,000 epochs), saves the complete validated CSV under
    `repo.raw_cache_dir` (zero epochs dropped) and stores a decimated map preview in DB JSON.
    """
    stats_out = dict(error_stats)
    if len(std_df) > LARGE_TRAJ_JSON_THRESHOLD:
        cols = [c for c in RAW_POINT_COLS if c in std_df.columns]
        csv_bytes = std_df[cols].to_csv(index=False).encode("utf-8")
        cache_path = repo.save_raw_csv_cache(trajectory_id, csv_bytes)
        stats_out["raw_storage_mode"] = "disk_csv"
        stats_out["raw_csv_path"] = cache_path
        step = max(1, math.ceil(len(std_df) / 1200))
        idxs = list(range(0, len(std_df), step))
        if idxs[-1] != len(std_df) - 1:
            idxs.append(len(std_df) - 1)
        stored_points = _df_to_json_records(std_df.iloc[idxs].reset_index(drop=True))
    else:
        stats_out["raw_storage_mode"] = "db_json"
        stats_out["raw_csv_path"] = None
        stored_points = _df_to_json_records(std_df)

    meta = repo.upsert_trajectory(
        trajectory_id=trajectory_id,
        filename=filename,
        source_type=source_type,
        point_count=len(std_df),
        anchor_count=int(math.ceil(len(std_df) / 10)),
        duration_sec=stats_out["duration_sec"],
        bbox=stats_out["bbox"],
        error_stats=stats_out,
        raw_points=stored_points,
    )
    meta["raw_storage_mode"] = stats_out["raw_storage_mode"]
    return meta


@app.post("/api/samples/load/{trajectory_id}", tags=["Samples"])
async def load_sample(
    trajectory_id: str,
    request: Request,
    start_epoch: int = Query(default=0, ge=0),
    max_epochs: int = Query(default=2500, ge=100, le=MAX_SAMPLE_EPOCHS),
    custom_id: str | None = Query(default=None),
) -> dict[str, Any]:
    pipe = _get_pipeline(request)
    repo = _get_repo(request)
    try:
        raw_df = pipe.load_sample_slice(trajectory_id, start_epoch=start_epoch, max_epochs=max_epochs)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    save_id = _sanitize_trajectory_id(custom_id) if custom_id else _sanitize_trajectory_id(f"{trajectory_id}_s{start_epoch}_n{len(raw_df)}")
    try:
        std_df, error_stats = pipe.parse_and_validate_gnss_df(raw_df, default_traj_id=save_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    std_df["trajectory_id"] = save_id
    meta = _persist_trajectory_df(
        repo=repo,
        trajectory_id=save_id,
        filename=f"amazon_gnss_all_trajectories.csv[{trajectory_id}:{start_epoch}+{len(std_df)}]",
        source_type="amazon_seattle_sample",
        std_df=std_df,
        error_stats=error_stats,
    )
    meta["sample_trajectory_id"] = trajectory_id
    return meta


@app.get("/api/trajectories", tags=["Trajectories"])
async def list_trajectories(request: Request) -> dict[str, Any]:
    repo = _get_repo(request)
    return {"trajectories": repo.list_trajectories()}


@app.post("/api/upload-gnss", tags=["Ingestion"])
async def upload_gnss(request: Request) -> dict[str, Any]:
    pipe = _get_pipeline(request)
    repo = _get_repo(request)
    content_type = request.headers.get("content-type", "").lower()

    filename = "uploaded.json"
    source_type = "json_upload"
    tid_override: str | None = None

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Missing multipart form field 'file'.")
        raw_bytes = await upload.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=400, detail=f"Uploaded file exceeds {MAX_UPLOAD_BYTES // (1024*1024)} MB limit.")
        filename = str(getattr(upload, "filename", None) or "uploaded.csv")
        source_type = "csv_upload"
        raw_tid = form.get("trajectory_id")
        if raw_tid:
            tid_override = str(raw_tid)
        default_tid = _sanitize_trajectory_id(tid_override or Path(filename).stem)
        try:
            std_df, error_stats = pipe.parse_csv_bytes(raw_bytes, default_traj_id=default_tid)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    elif "application/json" in content_type:
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("points"), list) or not payload["points"]:
            raise HTTPException(status_code=400, detail="JSON body must contain non-empty 'points' list.")
        tid_override = payload.get("trajectory_id")
        default_tid = _sanitize_trajectory_id(str(tid_override or "json_upload"))
        raw_df = pd.DataFrame(payload["points"])
        try:
            std_df, error_stats = pipe.parse_and_validate_gnss_df(raw_df, default_traj_id=default_tid)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        raise HTTPException(
            status_code=400,
            detail="Unsupported Content-Type. Use 'multipart/form-data' (CSV file) or 'application/json' (points array).",
        )

    final_tid = _sanitize_trajectory_id(tid_override or str(std_df["trajectory_id"].iloc[0]))
    std_df["trajectory_id"] = final_tid
    meta = _persist_trajectory_df(
        repo=repo,
        trajectory_id=final_tid,
        filename=filename,
        source_type=source_type,
        std_df=std_df,
        error_stats=error_stats,
    )
    meta["warning"] = None
    if len(std_df) < 60:
        meta["warning"] = (
            "Uploaded trajectory has fewer than 60 epochs; exact Step 12 5 s causal windows require >= 60 10 Hz epochs."
        )
    elif std_df["prec_pos_mode"].isna().any():
        meta["warning"] = (
            "Missing 'prec_pos_mode' channel values; Step 12 inference requires this field and will not fabricate it."
        )
    return meta


@app.post("/api/process-trajectory", tags=["Processing"])
async def process_trajectory_endpoint(body: ProcessTrajectoryRequest, request: Request) -> dict[str, Any]:
    pipe = _get_pipeline(request)
    repo = _get_repo(request)

    traj = repo.get_trajectory(body.trajectory_id)
    if traj is None:
        raise HTTPException(status_code=404, detail=f"Trajectory not found: '{body.trajectory_id}'.")

    es = traj.get("error_stats") or {}
    raw_csv_path = es.get("raw_csv_path")
    if raw_csv_path and Path(raw_csv_path).is_file():
        raw_df = pd.read_csv(raw_csv_path, low_memory=False)
    else:
        raw_df = pd.DataFrame(traj["raw_points"])

    tiers_to_run = ["primary", "secondary", "baseline"] if body.compare_all_models else [body.model_tier]
    if body.model_tier not in tiers_to_run:
        tiers_to_run.insert(0, body.model_tier)

    # Run shared GNSS feature extraction, physical gate masks, HMM Viterbi & network features ONCE
    try:
        multi = pipe.process_trajectory_multi(
            raw_df,
            trajectory_id=body.trajectory_id,
            model_tiers=tiers_to_run,
            stride=body.stride,
            use_step15_rules=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    results_by_tier: dict[str, dict[str, Any]] = multi["results_by_tier"]
    repo.save_runs([(out["run_meta"], out["points"]) for out in results_by_tier.values()])

    active_out = results_by_tier[body.model_tier]
    pts = active_out["points"]
    class_by_osm = _aggregate_class_by_osm(pts)
    matched_geojson = pipe.get_matched_roads_geojson([p["matched_osm_id"] for p in pts], class_by_osm)

    stored = repo.get_latest_results(body.trajectory_id, model_tier=body.model_tier)
    assert stored is not None

    comparison_by_tier = {}
    for tier, res in results_by_tier.items():
        rm = res["run_meta"]
        comparison_by_tier[tier] = {
            "run_id": rm["run_id"],
            "model_tier": tier,
            "model_name": rm["model_name"],
            "n_features": rm["summary_json"]["n_features"],
            "uses_osm_hw_tags": rm["summary_json"]["uses_osm_hw_tags"],
            "n_anchors": rm["n_anchors"],
            "class_counts": rm["class_counts_json"],
            "raw_ml_class_counts": rm["summary_json"]["raw_ml_class_counts"],
            "missingness_status_counts": rm["summary_json"]["missingness_status_counts"],
            "road_switches_nearest": rm["road_switches_nearest"],
            "road_switches_hmm": rm["road_switches_hmm"],
            "switch_reduction_pct": rm["switch_reduction_pct"],
            "mean_hmm_snap_m": rm["mean_hmm_snap_m"],
            "mean_hmm_conf": rm["mean_hmm_conf"],
            "inference_sec": rm["summary_json"]["inference_sec"],
            "context_digest": rm["summary_json"]["context_digest"],
        }

    return {
        "trajectory_id": body.trajectory_id,
        "filename": stored["filename"],
        "is_processed": True,
        "point_count": stored["point_count"],
        "bbox": stored["bbox"],
        "error_stats": stored["error_stats"],
        "latest_run": stored["latest_run"],
        "runs_by_tier": stored["runs_by_tier"],
        "comparison_by_tier": comparison_by_tier if body.compare_all_models else None,
        "hmm_runs_executed": multi["hmm_runs_executed"],
        "context_digest": multi["context_digest"],
        "shared_timings": multi["shared_timings"],
        "inference_sec_by_tier": multi["inference_sec_by_tier"],
        "points": pts,
        "raw_points_map": _decimate_raw_points_for_map(traj["raw_points"]),
        "matched_roads_geojson": matched_geojson,
    }


@app.get("/api/results/{trajectory_id}", tags=["Results"])
async def get_results(
    trajectory_id: str,
    request: Request,
    model_tier: Literal["primary", "secondary", "baseline"] | None = Query(default=None),
) -> dict[str, Any]:
    repo = _get_repo(request)
    pipe = _get_pipeline(request)
    stored = repo.get_latest_results(trajectory_id, model_tier=model_tier)
    if stored is None:
        raise HTTPException(status_code=404, detail=f"Trajectory not found: '{trajectory_id}'.")

    raw_pts = stored.pop("raw_points", [])
    stored["raw_points_map"] = _decimate_raw_points_for_map(raw_pts)
    if stored["is_processed"] and stored["points"]:
        class_by_osm = _aggregate_class_by_osm(stored["points"])
        stored["matched_roads_geojson"] = pipe.get_matched_roads_geojson(
            [p["matched_osm_id"] for p in stored["points"]], class_by_osm
        )
    else:
        stored["matched_roads_geojson"] = {"type": "FeatureCollection", "features": []}
    return stored


@app.get("/api/classification-summary", tags=["Summary"])
async def get_classification_summary(request: Request) -> dict[str, Any]:
    repo = _get_repo(request)
    return repo.get_classification_summary()
