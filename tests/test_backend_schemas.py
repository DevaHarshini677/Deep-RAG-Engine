
from pydantic import ValidationError

from backend.schemas import (
    HealthResponse,
    RootResponse,
    QueryRequest,
    SourceResponse,
    QueryResponse,
    DocumentUploadResponse,
    StatisticsResponse,
    IndexResponse,
    ErrorResponse
)


print("Initializing Backend Schema Tests...")


def expect_invalid(schema, data):

    try:
        schema(**data)

    except ValidationError:
        return

    raise AssertionError(
        "Expected validation error"
    )


# Test 1: Health response

health = HealthResponse(
    status="healthy",
    service="Deep RAG Engine",
    version="1.0.0"
)

assert health.status == "healthy"

print("\nHEALTH RESPONSE TEST PASSED")


# Test 2: Root response

root = RootResponse(
    message="Welcome",
    version="1.0.0",
    status="running",
    documentation="/docs",
    health_check="/health"
)

assert root.documentation == "/docs"

print("\nROOT RESPONSE TEST PASSED")


# Test 3: Valid question

query = QueryRequest(
    question="What is Machine Learning?"
)

assert query.top_k == 3

print("\nVALID QUERY TEST PASSED")


# Test 4: Whitespace normalization

query = QueryRequest(
    question="  What is RAG?  "
)

assert query.question == "What is RAG?"

print("\nQUERY NORMALIZATION TEST PASSED")


# Test 5: Empty question

expect_invalid(
    QueryRequest,
    {"question": ""}
)

print("\nEMPTY QUERY PROTECTION PASSED")


# Test 6: Whitespace-only question

expect_invalid(
    QueryRequest,
    {"question": "   "}
)

print("\nWHITESPACE QUERY PROTECTION PASSED")


# Test 7: Maximum question length

expect_invalid(
    QueryRequest,
    {"question": "a" * 2001}
)

print("\nQUERY LENGTH VALIDATION PASSED")


# Test 8: Invalid top_k

for value in [0, -1, 11]:

    expect_invalid(
        QueryRequest,
        {
            "question": "What is RAG?",
            "top_k": value
        }
    )

print("\nTOP K VALIDATION PASSED")


# Test 9: Unknown request fields

expect_invalid(
    QueryRequest,
    {
        "question": "What is RAG?",
        "unknown_field": True
    }
)

print("\nUNKNOWN FIELD PROTECTION PASSED")


# Test 10: Source response

source = SourceResponse(
    source_id=1,
    source="sample.txt",
    text="Machine Learning learns from data.",
    score=0.032787,
    retrieval_mode="hybrid",
    retrieval_score=0.032787,
    reranking_enabled=True,
    rerank_score=8.5,
    rerank_rank=1
)

assert source.source_id == 1

assert source.page is None

print("\nSOURCE RESPONSE TEST PASSED")


# Test 11: Complete query response

response = QueryResponse(
    question="What is Machine Learning?",
    rewritten_query="What is Machine Learning?",
    query_changed=False,
    query_rewriting_enabled=True,
    answer="Machine Learning learns from data [Source 1].",
    answer_status="grounding_validated",
    sources=[source],
    retrieved_chunks=1,
    candidate_chunks=1,
    accepted_chunks=1,
    rejected_chunks=0,
    acceptance_rate=1.0,
    relevance_filtering_enabled=True,
    relevance_threshold=0.0,
    citation_validation_enabled=True,
    citation_validation={"is_valid": True},
    grounding_validation_enabled=True,
    grounding_validation_applied=True,
    grounding_validation={"is_grounded": True},
    grounding_score=1.0
)

assert len(response.sources) == 1

assert response.grounding_score == 1.0

assert response.model_dump()["sources"][0][
    "source"
] == "sample.txt"

print("\nQUERY RESPONSE TEST PASSED")


# Test 12: Document upload response

upload = DocumentUploadResponse(
    source="sample.pdf",
    status="indexed",
    indexed_chunks=5,
    message="Document indexed successfully"
)

assert upload.indexed_chunks == 5

print("\nDOCUMENT UPLOAD RESPONSE TEST PASSED")


# Test 13: Duplicate document response

duplicate = DocumentUploadResponse(
    source="duplicate.pdf",
    status="duplicate",
    indexed_chunks=0,
    duplicate_type="file",
    original_document={
        "source": "sample.pdf"
    },
    message="Duplicate document skipped"
)

assert duplicate.status == "duplicate"

assert duplicate.indexed_chunks == 0

print("\nDUPLICATE RESPONSE TEST PASSED")


# Test 14: Invalid upload status

expect_invalid(
    DocumentUploadResponse,
    {
        "source": "sample.pdf",
        "status": "unknown",
        "indexed_chunks": 0,
        "message": "Invalid"
    }
)

print("\nUPLOAD STATUS VALIDATION PASSED")


# Test 15: Statistics response

statistics = StatisticsResponse(
    unique_documents=2,
    registered_file_hashes=2,
    registered_content_hashes=2,
    total_registered_chunks=5,
    skipped_duplicates=1,
    duplicate_detection_enabled=True,
    total_indexed_chunks=5,
    untracked_chunks=0
)

assert statistics.unique_documents == 2

assert statistics.skipped_duplicates == 1

print("\nSTATISTICS RESPONSE TEST PASSED")


# Test 16: Index response

index = IndexResponse(
    status="success",
    message="Index saved successfully",
    total_indexed_chunks=5
)

assert index.total_indexed_chunks == 5

print("\nINDEX RESPONSE TEST PASSED")


# Test 17: Error response

error = ErrorResponse(
    error="invalid_document",
    message="Unsupported document format"
)

assert error.error == "invalid_document"

print("\nERROR RESPONSE TEST PASSED")


print("\nAll backend schema tests passed!")
