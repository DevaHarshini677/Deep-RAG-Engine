
from unittest.mock import patch

from core.rag_pipeline import RAGPipeline


print("Initializing Citation Validation Pipeline...")


rag = RAGPipeline(
    enable_query_rewriting=False,
    enable_citation_validation=True,
    enable_grounding_validation=False
)


# Test 1: Configuration

assert rag.enable_citation_validation is True

assert (
    rag.citation_validator.require_citations
    is True
)

print("\nCONFIGURATION TEST PASSED")


# Test 2: Empty index protection

with patch.object(
    rag.llm,
    "generate"
) as mock_generate:

    empty = rag.ask(
        "What is Machine Learning?"
    )

    mock_generate.assert_not_called()

assert empty["sources"] == []

assert empty["answer_status"] == (
    "insufficient_context"
)

assert empty["citation_validation"]["is_valid"]

assert empty["citation_validation"]["is_abstention"]

print("\nEMPTY INDEX VALIDATION TEST PASSED")


# Test 3: Document indexing

count = rag.index_document(
    "data/documents/sample.txt"
)

assert count > 0

print("\nDOCUMENT INDEXING TEST PASSED")

print("Total indexed chunks:", count)


query = "What is Machine Learning?"


# Test 4: Live Gemini answer validation

result = rag.ask(
    query,
    top_k=3
)

assert result["answer_status"] == (
    "citation_validated"
)

assert result["citation_validation"]["is_valid"]

assert result["sources"]

assert result["invalid_citations"] == []

assert (
    result["citation_validation"]
    ["citation_validity_rate"]
    == 1.0
)

print("\nLIVE ANSWER VALIDATION TEST PASSED")

print("\nQuestion:", result["question"])

print("\nAnswer:", result["answer"])

print(
    "Answer status:",
    result["answer_status"]
)

print(
    "Valid citations:",
    result["citation_validation"]
    ["valid_citations"]
)

print(
    "Citation validity rate:",
    f"{result['citation_validation']['citation_validity_rate']:.2%}"
)


# Test 5: Source metadata preservation

for source in result["sources"]:

    assert source["source"] == "sample.txt"

    assert source["source_id"] == 1

    assert source["retrieval_mode"] == "hybrid"

    assert source["reranking_enabled"] is True

    assert source["is_relevant"] is True

    assert source["rerank_score"] is not None

    print("\nSource:", source["source"])

    print("Source ID:", source["source_id"])

    print(
        "Rerank score:",
        source["rerank_score"]
    )

print("\nSOURCE METADATA TEST PASSED")


# Test 6: Invalid source identifier

with patch.object(
    rag.llm,
    "generate",
    return_value=(
        "Machine Learning learns from "
        "data [Source 99]."
    )
):

    invalid = rag.ask(query)

assert invalid["answer_status"] == (
    "citation_validation_failed"
)

assert invalid["invalid_citations"] == [99]

assert invalid["sources"] == []

assert invalid["answer"] == (
    rag.CITATION_FAILURE_RESPONSE
)

assert not invalid["citation_validation"]["is_valid"]

print("\nINVALID CITATION PROTECTION TEST PASSED")


# Test 7: Missing citations

with patch.object(
    rag.llm,
    "generate",
    return_value=(
        "Machine Learning learns from data."
    )
):

    missing = rag.ask(query)

assert missing["answer_status"] == (
    "citation_validation_failed"
)

assert missing["citation_validation"][
    "missing_citations"
]

assert missing["sources"] == []

print("\nMISSING CITATION PROTECTION TEST PASSED")


# Test 8: Malformed citations

with patch.object(
    rag.llm,
    "generate",
    return_value=(
        "Machine Learning learns from "
        "data [Source X]."
    )
):

    malformed = rag.ask(query)

assert malformed["answer_status"] == (
    "citation_validation_failed"
)

assert malformed["citation_validation"][
    "malformed_citations"
]

assert malformed["sources"] == []

print("\nMALFORMED CITATION PROTECTION TEST PASSED")


# Test 9: Mixed valid and invalid citations

with patch.object(
    rag.llm,
    "generate",
    return_value=(
        "Machine Learning learns from data "
        "[Source 1] [Source 99]."
    )
):

    mixed = rag.ask(query)

assert mixed["answer_status"] == (
    "citation_validation_failed"
)

assert mixed["sources"] == []

assert mixed["invalid_citations"] == [99]

assert (
    mixed["citation_validation"]
    ["citation_validity_rate"]
    == 0.5
)

print("\nMIXED CITATION PROTECTION TEST PASSED")


# Test 10: Duplicate citations

with patch.object(
    rag.llm,
    "generate",
    return_value=(
        "Machine Learning learns from data "
        "[Source 1]. It identifies patterns "
        "[Source 1]."
    )
):

    duplicate = rag.ask(query)

assert duplicate["answer_status"] == (
    "citation_validated"
)

assert len(duplicate["sources"]) == 1

assert duplicate["citation_validation"][
    "duplicate_citation_count"
] == 1

print("\nDUPLICATE CITATION TEST PASSED")


# Test 11: Valid abstention

with patch.object(
    rag.llm,
    "generate",
    return_value=(
        rag.citation_validator
        .INSUFFICIENT_RESPONSE
    )
):

    abstention = rag.ask(query)

assert abstention["answer_status"] == (
    "insufficient_context"
)

assert abstention["citation_validation"][
    "is_abstention"
]

assert abstention["citation_validation"][
    "is_valid"
]

assert abstention["sources"] == []

print("\nVALID ABSTENTION TEST PASSED")


# Test 12: Disabled citation enforcement

rag.enable_citation_validation = False

baseline_answer = (
    "Machine Learning learns from data "
    "[Source 1] [Source 99]."
)

with patch.object(
    rag.llm,
    "generate",
    return_value=baseline_answer
):

    baseline = rag.ask(query)

assert baseline["answer"] == baseline_answer

assert baseline["answer_status"] == "unvalidated"

assert (
    baseline["citation_validation_enabled"]
    is False
)

assert baseline["invalid_citations"] == [99]

assert not baseline["citation_validation"][
    "is_valid"
]

assert len(baseline["sources"]) == 1

assert baseline["sources"][0]["source_id"] == 1

print("\nDISABLED VALIDATION TEST PASSED")


# Restore citation validation

rag.enable_citation_validation = True


# Test 13: Relevance filtering protection

original_threshold = (
    rag.relevance_filter.threshold
)

rag.relevance_filter.threshold = 100.0

with patch.object(
    rag.llm,
    "generate"
) as mock_generate:

    rejected = rag.ask(query)

    mock_generate.assert_not_called()

assert rejected["accepted_chunks"] == 0

assert rejected["sources"] == []

assert rejected["answer_status"] == (
    "insufficient_context"
)

assert rejected["citation_validation"][
    "is_abstention"
]

rag.relevance_filter.threshold = (
    original_threshold
)

print("\nRELEVANCE FILTER COMPATIBILITY TEST PASSED")


# Test 14: Empty query validation

try:

    rag.ask("")

except ValueError:

    print("\nEMPTY QUERY TEST PASSED")

else:

    raise AssertionError(
        "Empty query should raise ValueError"
    )


print("\nAll citation pipeline tests passed!")
