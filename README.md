# 🛰️ AI-Powered GNSS Map-Matching System

> Classify vehicle movement between **highways** and **service roads** using GNSS data, Hidden Markov Model map matching, and ML classification.

---

## Architecture

```
┌─────────────┐    ┌─────────────────┐    ┌──────────────┐
│  React +    │◄──►│  FastAPI         │◄──►│ PostgreSQL   │
│  Vite UI    │    │  Backend         │    │ + PostGIS    │
│  (Leaflet)  │    │                  │    │              │
└─────────────┘    └────────┬─────────┘    └──────────────┘
                            │
                   ┌────────▼─────────┐
                   │  ML Module       │
                   │  ┌─────────────┐ │
                   │  │ Training    │ │
                   │  │ Inference   │ │
                   │  └─────────────┘ │
                   └──────────────────┘
```

## Project Structure

```
├── backend/          → FastAPI REST API
├── frontend/         → React + Vite map interface
├── ml/               → ML training & inference pipelines
├── data/             → Raw/processed GNSS data & OSM extracts
├── scripts/          → Utility scripts (DB init, OSM download)
├── docker/           → Docker & Compose configuration
└── docs/             → Documentation & architecture notes
```

## Quick Start

### Prerequisites

- Python 3.11+
- Node.js 18+ & npm
- PostgreSQL 15+ with PostGIS extension
- (Optional) Docker & Docker Compose

### 1. Clone & configure

```bash
git clone <repo-url> && cd gnss-map-matching
cp .env.example .env
# Edit .env with your database credentials and settings
```

### 2. Backend setup

```bash
cd backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

API docs available at: `http://localhost:8000/docs`

### 3. Frontend setup

```bash
cd frontend
npm install
npm run dev
```

App available at: `http://localhost:5173`

### 4. Database setup

```bash
# Create PostGIS-enabled database
psql -U postgres -c "CREATE DATABASE gnss_map_matching;"
psql -U postgres -d gnss_map_matching -c "CREATE EXTENSION postgis;"

# Run migrations
cd backend
alembic upgrade head
```

### 5. Docker (alternative)

```bash
docker compose -f docker/docker-compose.yml up --build
```

## ML Pipeline

```bash
# Train a classifier
cd ml
python -m training.train --data ../data/processed --output models/

# Evaluate
python -m training.evaluate --model models/classifier.joblib
```

## API Endpoints

| Method | Endpoint               | Description                           |
|--------|------------------------|---------------------------------------|
| GET    | `/api/v1/health`       | Health check                          |
| POST   | `/api/v1/classify`     | Classify a GNSS trace                 |
| POST   | `/api/v1/trace/upload` | Upload and store a GNSS trace         |
| GET    | `/api/v1/trace/{id}`   | Retrieve a processed trace            |
| GET    | `/api/v1/roads/nearby` | Query nearby road segments            |

## Tech Stack

| Layer      | Technology                                    |
|------------|-----------------------------------------------|
| Frontend   | React 18, Vite, Leaflet.js, Tailwind CSS      |
| Backend    | Python 3.11, FastAPI, SQLAlchemy, Alembic      |
| Database   | PostgreSQL 15 + PostGIS 3.4                   |
| ML         | scikit-learn, XGBoost, ONNX Runtime, SHAP     |
| Geospatial | GeoPandas, Shapely, OSMnx, Rtree              |
| DevOps     | Docker, Docker Compose, GitHub Actions         |

## License

MIT
