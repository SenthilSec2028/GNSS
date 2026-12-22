"""
Pydantic schemas for API request/response validation.
"""

from datetime import datetime

from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════
# Shared / Primitives
# ═══════════════════════════════════════════════

class GNSSPoint(BaseModel):
    """A single GNSS fix."""

    latitude: float = Field(..., ge=-90, le=90, description="WGS-84 latitude")
    longitude: float = Field(..., ge=-180, le=180, description="WGS-84 longitude")
    timestamp: datetime = Field(..., description="UTC timestamp of the fix")
    speed_mps: float | None = Field(None, ge=0, description="Speed in m/s (if available)")
    heading_deg: float | None = Field(None, ge=0, lt=360, description="Heading in degrees")
    hdop: float | None = Field(None, ge=0, description="Horizontal dilution of precision")


class ClassifiedPoint(BaseModel):
    """A GNSS point with its classification result."""

    latitude: float
    longitude: float
    timestamp: datetime
    classification: str = Field(..., description="'highway' or 'service_road'")
    confidence: float = Field(..., ge=0, le=1, description="Model confidence score")
    matched_road_name: str | None = Field(None, description="Name of the matched road segment")
    matched_road_type: str | None = Field(None, description="OSM highway tag of matched segment")
    snap_distance_m: float | None = Field(None, description="Distance to matched road in meters")


# ═══════════════════════════════════════════════
# Classification
# ═══════════════════════════════════════════════

class ClassifyRequest(BaseModel):
    """Request body for /classify endpoint."""

    trace: list[GNSSPoint] = Field(..., min_length=2, description="Ordered list of GNSS fixes")
    model_version: str | None = Field(None, description="Specific model version to use")


class ClassifyResponse(BaseModel):
    """Response from /classify endpoint."""

    trace_id: str = Field(..., description="Unique identifier for this classification run")
    point_count: int
    highway_count: int
    service_road_count: int
    points: list[ClassifiedPoint]


# ═══════════════════════════════════════════════
# Traces
# ═══════════════════════════════════════════════

class TraceResponse(BaseModel):
    """Response for a stored trace."""

    id: int
    filename: str
    uploaded_at: datetime
    point_count: int
    is_classified: bool
    bbox: dict | None = Field(None, description="Bounding box {min_lat, min_lon, max_lat, max_lon}")
