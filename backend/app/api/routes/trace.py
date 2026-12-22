"""
Trace management endpoints.

POST /trace/upload — Upload a GNSS trace file (CSV / GPX)
GET  /trace/{id}   — Retrieve a stored trace with matched results
GET  /roads/nearby — Query nearby road segments
"""

from fastapi import APIRouter, HTTPException, UploadFile, File

from app.models.schemas import TraceResponse

router = APIRouter()


@router.post("/trace/upload")
async def upload_trace(file: UploadFile = File(...)):
    """
    Upload a GNSS trace file (CSV or GPX format).

    The file is parsed, cleaned, and stored in the database.
    """
    # TODO: Parse file, validate, store in PostGIS
    raise HTTPException(
        status_code=501,
        detail="Trace upload not implemented yet",
    )


@router.get("/trace/{trace_id}", response_model=TraceResponse)
async def get_trace(trace_id: int):
    """Retrieve a processed trace by ID."""
    # TODO: Query database for trace and classification results
    raise HTTPException(
        status_code=501,
        detail="Trace retrieval not implemented yet",
    )


@router.get("/roads/nearby")
async def get_nearby_roads(lat: float, lon: float, radius_m: float = 100.0):
    """Query nearby road segments from PostGIS within a given radius."""
    # TODO: Spatial query against road_segments table
    raise HTTPException(
        status_code=501,
        detail="Road query not implemented yet",
    )
