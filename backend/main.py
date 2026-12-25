import os
import secrets

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from backend.config import CLOUD_MODE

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
        "hybrid retrieval, optional reranking, "
        "citation validation, grounding verification "
        "and persistent duplicate detection."
    ),
    version="1.0.0"
)


# Protect cloud API endpoints

@app.middleware("http")
async def authenticate_request(request: Request, call_next):

    if CLOUD_MODE and request.url.path not in {"/", "/health"}:

        expected = os.getenv("DEEP_RAG_API_TOKEN", "")
        supplied = request.headers.get("X-API-Key", "")

        if not expected:
            return JSONResponse(
                status_code=503,
                content={"detail": "API security is not configured."}
            )

        if not secrets.compare_digest(
            supplied.encode("utf-8"),
            expected.encode("utf-8")
        ):
            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized API request."}
            )

    return await call_next(request)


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