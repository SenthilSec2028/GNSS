"""
SQLAlchemy ORM models for PostGIS-backed tables.
"""

from datetime import datetime

from geoalchemy2 import Geometry
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Boolean, Text
from sqlalchemy.orm import relationship

from app.core.database import Base


class Trace(Base):
    """A complete GNSS trace (collection of GPS fixes)."""

    __tablename__ = "traces"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    uploaded_at = Column(DateTime, default=datetime.utcnow)
    point_count = Column(Integer, default=0)
    is_classified = Column(Boolean, default=False)
    bbox = Column(Geometry("POLYGON", srid=4326), nullable=True)

    # Relationships
    points = relationship("TracePoint", back_populates="trace", cascade="all, delete-orphan")


class TracePoint(Base):
    """A single GNSS fix within a trace, stored as a PostGIS point."""

    __tablename__ = "trace_points"

    id = Column(Integer, primary_key=True, index=True)
    trace_id = Column(Integer, ForeignKey("traces.id", ondelete="CASCADE"), nullable=False)
    timestamp = Column(DateTime, nullable=False)
    geom = Column(Geometry("POINT", srid=4326), nullable=False)
    speed_mps = Column(Float, nullable=True)
    heading_deg = Column(Float, nullable=True)
    hdop = Column(Float, nullable=True)

    # Classification results
    classification = Column(String(20), nullable=True)  # 'highway' | 'service_road'
    confidence = Column(Float, nullable=True)
    matched_road_id = Column(Integer, ForeignKey("road_segments.id"), nullable=True)
    snap_distance_m = Column(Float, nullable=True)

    # Relationships
    trace = relationship("Trace", back_populates="points")
    matched_road = relationship("RoadSegment", back_populates="matched_points")


class RoadSegment(Base):
    """An OSM road segment stored as a PostGIS linestring."""

    __tablename__ = "road_segments"

    id = Column(Integer, primary_key=True, index=True)
    osm_id = Column(String(50), unique=True, index=True)
    name = Column(Text, nullable=True)
    highway_type = Column(String(50), nullable=False)  # motorway, trunk, primary, service, etc.
    lanes = Column(Integer, nullable=True)
    max_speed_kmh = Column(Integer, nullable=True)
    is_oneway = Column(Boolean, default=False)
    geom = Column(Geometry("LINESTRING", srid=4326), nullable=False)

    # Relationships
    matched_points = relationship("TracePoint", back_populates="matched_road")
