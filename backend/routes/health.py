
from fastapi import APIRouter

from backend.schemas import HealthResponse


router = APIRouter(
    tags=["Health"]
)


@router.get(
    "/health",
    response_model=HealthResponse
)
def health_check():

    return {
        "status": "healthy",
        "service": "Deep RAG Engine",
        "version": "1.0.0"
    }
