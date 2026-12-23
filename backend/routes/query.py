
import logging

from fastapi import (
    APIRouter,
    Depends,
    HTTPException
)

from backend.schemas import (
    QueryRequest,
    QueryResponse
)

from backend.services.rag_service import (
    RAGService,
    get_rag_service
)


logger = logging.getLogger(__name__)


router = APIRouter(
    tags=["Question Answering"]
)


@router.post(
    "/query",
    response_model=QueryResponse
)
def ask_question(
    request: QueryRequest,
    rag: RAGService = Depends(get_rag_service)
):

    try:

        result = rag.ask(
            question=request.question,
            top_k=request.top_k
        )

        return QueryResponse.model_validate(
            result
        )

    except Exception as error:

        logger.error(
            "Question answering failed: %s",
            type(error).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Question answering failed. Please try again."
        ) from error
