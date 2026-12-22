"""
Async PostgreSQL + PostGIS database engine and session factory.

Uses SQLAlchemy's async API with the psycopg 3 driver.
"""

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.config import settings

# ── Engine ──────────────────────────────────────
engine = create_async_engine(
    settings.DATABASE_URL,
    hide_parameters=True,
    pool_size=10,
    max_overflow=20,
)

# ── Session factory ─────────────────────────────
async_session = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


# ── Base model ──────────────────────────────────
class Base(DeclarativeBase):
    """Declarative base for all ORM models."""

    pass


async def get_db_session() -> AsyncSession:
    """Dependency that yields an async database session."""
    async with async_session() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
