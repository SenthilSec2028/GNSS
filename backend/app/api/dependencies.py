"""API-level dependency injection (database sessions, ML model, etc.)."""

# TODO: Implement these dependencies

# from app.core.database import get_db_session
# from app.services.classification import get_classifier


async def get_db():
    """Yield an async database session."""
    # TODO: Implement with SQLAlchemy async session
    raise NotImplementedError("Database session not configured yet")


async def get_classifier():
    """Return the loaded ML classifier instance."""
    # TODO: Load from app state set during lifespan
    raise NotImplementedError("ML classifier not loaded yet")
