"""
Classification endpoints.

POST /classify — Accept a GNSS trace and return highway vs service-road classification.
"""

from fastapi import APIRouter, HTTPException

from app.models.schemas import ClassifyRequest, ClassifyResponse

router = APIRouter()


@router.post("/classify", response_model=ClassifyResponse)
async def classify_trace(request: ClassifyRequest):
    """
    Classify each point in a GNSS trace as highway or service road.

    Pipeline:
        1. Clean / filter raw GPS fixes
        2. Map-match to candidate road segments (HMM)
        3. Extract features (kinematic + geometric + contextual)
        4. Run ML classifier
        5. Return per-point classification with confidence
    """
    # TODO: Implement the full classification pipeline
    raise HTTPException(
        status_code=501,
        detail="Classification pipeline not implemented yet",
    )
