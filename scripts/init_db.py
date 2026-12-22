"""
Initialize the PostgreSQL + PostGIS database.

Usage:
    python scripts/init_db.py

Creates the database, enables PostGIS extension,
and runs Alembic migrations.
"""

import asyncio
import logging

logger = logging.getLogger(__name__)


async def init_database():
    """
    Initialize the database:
    1. Create PostGIS extension
    2. Create all tables via SQLAlchemy
    """
    # TODO: Implement
    #
    # from sqlalchemy import text
    # from app.core.database import engine, Base
    #
    # async with engine.begin() as conn:
    #     await conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
    #     await conn.run_sync(Base.metadata.create_all)
    #
    # logger.info("Database initialized successfully")

    logger.warning("Database initialization not yet implemented")


def main():
    asyncio.run(init_database())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
