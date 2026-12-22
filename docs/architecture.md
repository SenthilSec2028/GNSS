# System Architecture

## High-Level Overview

```
┌──────────────┐     HTTP/JSON      ┌──────────────────────┐
│   React +    │ ◄────────────────► │   FastAPI Backend     │
│   Vite UI    │     REST API       │                      │
│   (Leaflet)  │                    │  ┌────────────────┐  │
└──────────────┘                    │  │ Map Matching    │  │
                                    │  │ Service (HMM)   │  │
                                    │  └───────┬────────┘  │
                                    │          │           │
                                    │  ┌───────▼────────┐  │
                                    │  │ Classification  │  │
                                    │  │ Service (ONNX)  │  │
                                    │  └────────────────┘  │
                                    └──────────┬───────────┘
                                               │
                              ┌────────────────┼────────────────┐
                              │                │                │
                     ┌────────▼──────┐  ┌──────▼──────┐  ┌─────▼──────┐
                     │  PostgreSQL   │  │ ML Models   │  │   OSM      │
                     │  + PostGIS    │  │ (.onnx)     │  │  Road Net  │
                     └───────────────┘  └─────────────┘  └────────────┘
```

## Data Flow

1. **Upload**: User uploads a GNSS trace (CSV/GPX) via the React UI
2. **Ingest**: Backend parses and stores raw points in PostGIS
3. **Clean**: GPS noise filtering (median + optional Kalman filter)
4. **Match**: HMM map matcher snaps points to candidate road segments
5. **Features**: Extract kinematic, geometric, and contextual features
6. **Classify**: ONNX model predicts highway vs service road per point
7. **Display**: Classified trace rendered on Leaflet map with color coding

## Module Boundaries

| Module | Responsibility | Interface |
|--------|---------------|-----------|
| `backend/app/api/` | HTTP layer, request validation | FastAPI routers |
| `backend/app/services/map_matching.py` | HMM-based map matching | `MapMatchingService.match_trace()` |
| `backend/app/services/classification.py` | ML inference orchestration | `ClassificationService.classify()` |
| `ml/training/` | Offline model training pipeline | CLI scripts |
| `ml/inference/` | Model loading and prediction | `GNSSPredictor.predict()` |
| `frontend/src/` | Interactive map visualization | React components |

## Database Schema (PostGIS)

- `traces` — metadata for uploaded GNSS files
- `trace_points` — individual GPS fixes with geometry column
- `road_segments` — OSM road geometries with attributes

All geometry columns use SRID 4326 (WGS-84).
