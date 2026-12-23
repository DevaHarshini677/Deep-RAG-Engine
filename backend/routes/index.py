import logging

from fastapi import (
    APIRouter,
    Depends,
    HTTPException
)

from backend.config import VECTOR_INDEX_DIR

from backend.schemas import IndexResponse

from backend.services.rag_service import (
    RAGService,
    get_rag_service
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/index",
    tags=["Index Management"]
)


# Save vector index

@router.post(
    "/save",
    response_model=IndexResponse
)
def save_index(
    rag: RAGService = Depends(get_rag_service)
):

    try:

        if rag.get_total_chunks() == 0:

            raise HTTPException(
                status_code=400,
                detail="Cannot save an empty index"
            )

        result = rag.save_index()

        return IndexResponse.model_validate(
            result
        )

    except HTTPException:
        raise

    except Exception as error:

        logger.error(
            "Index save failed: %s",
            type(error).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to save vector index"
        ) from error


# Load vector index

@router.post(
    "/load",
    response_model=IndexResponse
)
def load_index(
    rag: RAGService = Depends(get_rag_service)
):

    try:

        index_file = (
            VECTOR_INDEX_DIR / "index.faiss"
        )

        metadata_file = (
            VECTOR_INDEX_DIR / "chunks.json"
        )

        if not (
            index_file.is_file()
            and metadata_file.is_file()
        ):

            raise HTTPException(
                status_code=404,
                detail="Saved vector index not found"
            )

        result = rag.load_index()

        return IndexResponse.model_validate(
            result
        )

    except HTTPException:
        raise

    except Exception as error:

        logger.error(
            "Index load failed: %s",
            type(error).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to load vector index"
        ) from error