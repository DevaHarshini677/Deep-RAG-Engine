
from math import isfinite

from core.rag_pipeline import RAGPipeline


print("Initializing Deep RAG Engine...")

rag = RAGPipeline()


# Test default configuration

assert rag.retriever.retrieval_mode == "hybrid"

assert rag.retriever.enable_reranking is True

assert rag.retriever.reranker is None

print("\nDEFAULT CONFIGURATION TEST PASSED")


# Test empty index handling

empty_result = rag.ask(
    "What is machine learning?"
)

assert empty_result["retrieved_chunks"] == 0

assert empty_result["sources"] == []

assert "sufficient information" in (
    empty_result["answer"]
)

assert rag.retriever.reranker is None

print("\nEMPTY INDEX TEST PASSED")


# Test document indexing

count = rag.index_document(
    "data/documents/sample.txt"
)

assert count > 0

assert rag.get_total_chunks() == count

print("\nDOCUMENT INDEXING TEST PASSED")

print("Total indexed chunks:", count)


# Test complete question answering

query = "What is Machine Learning?"

result = rag.ask(query, top_k=3)

assert result["question"] == query

assert result["answer"].strip()

assert result["retrieved_chunks"] > 0

assert rag.retriever.reranker is not None

print("\nRAG ANSWER GENERATION TEST PASSED")

print("\nQuestion:")

print(result["question"])

print("\nGenerated Answer:")

print(result["answer"])


# Test source citations

assert result["sources"], (
    "No valid source citations returned"
)

assert not result["invalid_citations"], (
    "Invalid citation identifiers detected"
)

print("\nSOURCE CITATION TEST PASSED")

print("\nSources:")


for source in result["sources"]:

    # Hybrid retrieval assertions

    assert source["retrieval_mode"] == "hybrid", (
        "Expected hybrid retrieval mode"
    )

    assert source["semantic_score"] is not None, (
        "Semantic score is missing"
    )

    assert source["keyword_score"] is not None, (
        "Keyword score is missing"
    )

    assert source["semantic_rank"] is not None, (
        "Semantic rank is missing"
    )

    assert source["keyword_rank"] is not None, (
        "Keyword rank is missing"
    )

    # Cross-Encoder assertions

    assert source["reranking_enabled"] is True, (
        "Reranking is not enabled"
    )

    assert source["rerank_score"] is not None, (
        "Rerank score is missing"
    )

    assert isfinite(source["rerank_score"]), (
        "Invalid rerank score"
    )

    assert source["rerank_rank"] is not None, (
        "Rerank rank is missing"
    )

    assert source["rerank_rank"] >= 1, (
        "Invalid rerank rank"
    )

    assert (
        source["retrieval_score"]
        == source["score"]
    ), "Original retrieval score changed"

    # Display source information

    print("\nSource ID:", source["source_id"])

    print("Document:", source["source"])

    print("Page:", source["page"])

    print(
        "Retrieval mode:",
        source["retrieval_mode"]
    )

    print(
        "Retrieval score:",
        round(source["retrieval_score"], 6)
    )

    print(
        "Semantic score:",
        source["semantic_score"]
    )

    print(
        "Keyword score:",
        source["keyword_score"]
    )

    print(
        "Semantic rank:",
        source["semantic_rank"]
    )

    print(
        "Keyword rank:",
        source["keyword_rank"]
    )

    print(
        "Reranking enabled:",
        source["reranking_enabled"]
    )

    print(
        "Rerank score:",
        round(source["rerank_score"], 6)
    )

    print(
        "Rerank rank:",
        source["rerank_rank"]
    )

    print("Content:", source["text"])


print("\nHYBRID RETRIEVAL VALIDATION TEST PASSED")

print("\nCROSS-ENCODER VALIDATION TEST PASSED")


# Test unrelated question

unrelated = rag.ask(
    "Who won the FIFA World Cup in 2018?"
)

print("\nUNRELATED QUESTION RESPONSE:")

print(unrelated["answer"])

assert "sufficient information" in (
    unrelated["answer"].lower()
), "Expected insufficient-context response"

print("\nINSUFFICIENT CONTEXT TEST PASSED")


# Test empty query

try:

    rag.ask("")

except ValueError:

    print("\nEMPTY QUERY TEST PASSED")

else:

    raise AssertionError(
        "Empty query should raise ValueError"
    )


print("\nAll RAG pipeline tests passed!")
