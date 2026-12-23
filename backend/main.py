from fastapi import FastAPI

from backend.routes.health import (
    router as health_router
)

from backend.routes.documents import (
    router as documents_router
)

from backend.routes.query import (
    router as query_router
)

from backend.routes.index import (
    router as index_router
)

from backend.schemas import RootResponse


app = FastAPI(
    title="Deep RAG Engine API",
    description=(
        "An advanced Retrieval-Augmented Generation "
        "system with intelligent document processing, "
        "hybrid retrieval, cross-encoder reranking, "
        "citation validation, grounding verification "
        "and persistent duplicate detection."
    ),
    version="1.0.0"
)


# Register API routes

app.include_router(health_router)

app.include_router(documents_router)

app.include_router(query_router)

app.include_router(index_router)


# Root endpoint

@app.get(
    "/",
    tags=["General"],
    response_model=RootResponse
)
def root():

    return {
        "message": "Welcome to Deep RAG Engine API",
        "version": "1.0.0",
        "status": "running",
        "documentation": "/docs",
        "health_check": "/health"
    }