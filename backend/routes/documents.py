import logging

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Depends,
    HTTPException
)

from backend.config import (
    MAX_UPLOAD_SIZE_BYTES,
    MAX_UPLOAD_SIZE_MB
)

from backend.schemas import (
    DocumentUploadResponse,
    StatisticsResponse,
    DocumentListResponse
)

from backend.services.rag_service import (
    RAGService,
    get_rag_service
)

from backend.services.document_service import (
    DocumentService,
    get_document_service
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)


# Document Upload API

@router.post(
    "/upload",
    response_model=DocumentUploadResponse
)
def upload_document(
    file: UploadFile = File(...),
    rag: RAGService = Depends(get_rag_service),
    documents: DocumentService = Depends(
        get_document_service
    )
):

    try:

        filename = documents.validate_filename(
            file.filename
        )

        content = file.file.read(
            MAX_UPLOAD_SIZE_BYTES + 1
        )

        if len(content) > MAX_UPLOAD_SIZE_BYTES:

            raise HTTPException(
                status_code=413,
                detail=(
                    f"File size exceeds "
                    f"{MAX_UPLOAD_SIZE_MB} MB limit"
                )
            )

        return documents.process_document(
            filename=filename,
            content=content,
            rag_service=rag
        )

    except HTTPException:
        raise

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:

        logger.exception(
            "Document processing failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Document processing failed"
        ) from error

    finally:

        file.file.close()


# Document Statistics API

@router.get(
    "/statistics",
    response_model=StatisticsResponse
)
def get_document_statistics(
    rag: RAGService = Depends(get_rag_service)
):

    try:

        statistics = rag.get_statistics()

        return StatisticsResponse.model_validate(
            statistics
        )

    except Exception as error:

        logger.error(
            "Statistics retrieval failed: %s",
            type(error).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve document statistics"
        ) from error


# Document Listing API

@router.get(
    "",
    response_model=DocumentListResponse
)
def list_documents(
    rag: RAGService = Depends(get_rag_service)
):

    try:

        result = rag.get_documents()

        return DocumentListResponse.model_validate(
            result
        )

    except Exception as error:

        logger.error(
            "Document listing failed: %s",
            type(error).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve document list"
        ) from error