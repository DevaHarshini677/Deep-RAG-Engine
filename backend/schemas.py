
from typing import Any, Literal

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator
)


# Health check response

class HealthResponse(BaseModel):

    status: str

    service: str

    version: str


# Root endpoint response

class RootResponse(BaseModel):

    message: str

    version: str

    status: str

    documentation: str

    health_check: str


# Question answering request

class QueryRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Question about indexed documents"
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of context chunks to retrieve"
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str):

        value = value.strip()

        if not value:
            raise ValueError(
                "Question cannot be empty"
            )

        return value


# Individual source citation

class SourceResponse(BaseModel):

    source_id: int

    source: str

    page: int | None = None

    text: str

    score: float

    semantic_score: float | None = None

    keyword_score: float | None = None

    semantic_rank: int | None = None

    keyword_rank: int | None = None

    retrieval_mode: str

    retrieval_score: float

    rerank_score: float | None = None

    rerank_rank: int | None = None

    reranking_enabled: bool

    is_relevant: bool | None = None

    relevance_threshold: float | None = None


# Question answering response

class QueryResponse(BaseModel):

    question: str

    rewritten_query: str

    query_changed: bool

    query_rewriting_enabled: bool

    answer: str

    answer_status: str

    sources: list[SourceResponse] = Field(
        default_factory=list
    )

    retrieved_chunks: int

    candidate_chunks: int

    accepted_chunks: int

    rejected_chunks: int

    acceptance_rate: float

    relevance_filtering_enabled: bool

    relevance_threshold: float | None = None

    citation_validation_enabled: bool

    citation_validation: dict[str, Any]

    invalid_citations: list[int] = Field(
        default_factory=list
    )

    grounding_validation_enabled: bool

    grounding_validation_applied: bool

    grounding_validation: dict[str, Any] | None = None

    grounding_score: float | None = None


# Document upload response

class DocumentUploadResponse(BaseModel):

    source: str

    status: Literal[
        "indexed",
        "duplicate",
        "empty"
    ]

    indexed_chunks: int = Field(ge=0)

    duplicate_type: str | None = None

    original_document: dict[str, Any] | None = None

    message: str


# Duplicate detection statistics

class StatisticsResponse(BaseModel):

    unique_documents: int = Field(ge=0)

    registered_file_hashes: int = Field(ge=0)

    registered_content_hashes: int = Field(ge=0)

    total_registered_chunks: int = Field(ge=0)

    skipped_duplicates: int = Field(ge=0)

    duplicate_detection_enabled: bool

    total_indexed_chunks: int = Field(ge=0)

    untracked_chunks: int = Field(ge=0)


# Index save and load response

class IndexResponse(BaseModel):

    status: str

    message: str

    total_indexed_chunks: int = Field(ge=0)


# Structured error response

class ErrorResponse(BaseModel):

    error: str

    message: str
# Individual indexed document

class DocumentInfoResponse(BaseModel):

    document_id: str

    source: str

    file_type: str

    chunk_count: int = Field(ge=1)


# Document listing response

class DocumentListResponse(BaseModel):

    total_documents: int = Field(ge=0)

    total_indexed_chunks: int = Field(ge=0)

    untracked_chunks: int = Field(ge=0)

    documents: list[DocumentInfoResponse] = Field(
        default_factory=list
    )