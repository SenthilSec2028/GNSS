"""
Application configuration loaded from environment variables.

Supports PostgreSQL 18 via psycopg3 (`postgresql+psycopg://...`) with optional
explicit SQLite fallback strictly for local testing when PostgreSQL credentials
are not yet configured in `.env`.
"""

from pathlib import Path
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Global application settings."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    # ── App ─────────────────────────────────────
    APP_NAME: str = "gnss-map-matching"
    APP_TITLE: str = "DEVELOPING MAP-MATCHING: AI-ML TECHNIQUES FOR CLASSIFYING HIGHWAY AND SERVICE ROAD"
    APP_ENV: str = "development"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    # ── Server ──────────────────────────────────
    BACKEND_HOST: str = "127.0.0.1"
    BACKEND_PORT: int = 8000
    CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://127.0.0.1:8000", "http://localhost:8000"]
    SECRET_KEY: SecretStr | None = None

    # ── Database (PostgreSQL primary; explicit SQLite fallback if unconfigured) ──
    POSTGRES_USER: str = "gnss_user"
    POSTGRES_PASSWORD: SecretStr | None = None
    POSTGRES_DB: str = "gnss_map_matching"
    POSTGRES_HOST: str = "127.0.0.1"
    POSTGRES_PORT: int = 5432
    ALLOW_SQLITE_FALLBACK: bool = False
    SQLITE_FALLBACK_PATH: str = str(PROJECT_ROOT / "data/runtime/gnss_step16_fallback.db")

    @property
    def DATABASE_URL(self) -> URL:
        return self.SYNC_POSTGRES_URL

    @property
    def SYNC_POSTGRES_URL(self) -> URL:
        # Pass a URL object directly. Special characters stay literal and repr masks the password.
        return URL.create(
            "postgresql+psycopg", username=self.POSTGRES_USER,
            password=self.POSTGRES_PASSWORD.get_secret_value() if self.POSTGRES_PASSWORD else None,
            host=self.POSTGRES_HOST, port=self.POSTGRES_PORT, database=self.POSTGRES_DB,
        )

    # ── Step 12 Frozen Models & Project Assets ──
    PROJECT_ROOT_DIR: str = str(PROJECT_ROOT)
    MANIFEST_PATH: str = str(PROJECT_ROOT / "ml/models/seattle_final_models_manifest_v1.json")
    DEFAULT_MODEL_TIER: str = "primary"
    ROADS_GEOJSON_PATH: str = str(PROJECT_ROOT / "data/labels/seattle/seattle_roads_labeled_v2.geojson")
    SAMPLE_TRAJ_CSV: str = str(PROJECT_ROOT / "data/processed/amazon_gnss/amazon_gnss_all_trajectories.csv")
    FEATURES_V2_CSV: str = str(PROJECT_ROOT / "data/processed/amazon_gnss/amazon_gnss_features_v2.csv")

    # ── OSM ─────────────────────────────────────
    OSM_OVERPASS_URL: str = "https://overpass-api.de/api/interpreter"
    OSM_CACHE_DIR: str = str(PROJECT_ROOT / "data/osm")


settings = Settings()
