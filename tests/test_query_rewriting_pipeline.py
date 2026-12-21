
from math import isfinite
from unittest.mock import patch

from core.rag_pipeline import RAGPipeline


print("Initializing Query Rewriting RAG Pipeline...")

rag = RAGPipeline()


# Test 1: Default configuration

assert rag.enable_query_rewriting is True

assert rag.retriever.enable_reranking is True

assert rag.retriever.retrieval_mode == "hybrid"

assert rag.query_rewriter.llm is rag.llm

print("\nDEFAULT CONFIGURATION TEST PASSED")


# Test 2: Empty index without API calls

with patch.object(
    rag.llm,
    "generate"
) as mock_generate:

    empty_result = rag.ask(
        "Can u tell me what ML is?"
    )

    mock_generate.assert_not_called()

assert empty_result["retrieved_chunks"] == 0

assert empty_result["sources"] == []

assert empty_result["query_changed"] is False

assert "sufficient information" in (
    empty_result["answer"]
)

assert rag.retriever.reranker is None

print("\nEMPTY INDEX API PROTECTION TEST PASSED")


# Test 3: Document indexing

count = rag.index_document(
    "data/documents/sample.txt"
)

assert count > 0

assert rag.get_total_chunks() == count

print("\nDOCUMENT INDEXING TEST PASSED")

print("Total indexed chunks:", count)


# Test 4: Live query rewriting and retrieval

query = "Can u tell me what ML is?"

with patch.object(
    rag.retriever,
    "retrieve",
    wraps=rag.retriever.retrieve
) as tracked_retrieve:

    with patch.object(
        rag.prompt_builder,
        "build_prompt",
        wraps=rag.prompt_builder.build_prompt
    ) as tracked_prompt:

        result = rag.ask(
            query,
            top_k=3
        )

        tracked_retrieve.assert_called_once_with(
            result["rewritten_query"],
            top_k=3
        )

        assert tracked_prompt.call_args.args[0] == query

assert result["question"] == query

assert result["rewritten_query"].strip()

assert result["query_rewriting_enabled"] is True

assert result["query_changed"] is True

assert result["retrieved_chunks"] > 0

print("\nQUERY REWRITING INTEGRATION TEST PASSED")

print("\nOriginal query:")

print(result["question"])

print("\nRewritten query:")

print(result["rewritten_query"])

print("\nQuery changed:")

print(result["query_changed"])


# Test 5: Answer generation

assert result["answer"].strip()

assert "machine learning" in (
    result["answer"].lower()
)

assert "sufficient information" not in (
    result["answer"].lower()
)

print("\nANSWER GENERATION TEST PASSED")

print("\nGenerated Answer:")

print(result["answer"])


# Test 6: Source citations

assert result["sources"], (
    "No source citations returned"
)

assert not result["invalid_citations"], (
    "Invalid source citations detected"
)

print("\nSOURCE CITATION TEST PASSED")


# Test 7: Hybrid and reranking metadata

for source in result["sources"]:

    assert source["retrieval_mode"] == "hybrid"

    assert source["reranking_enabled"] is True

    assert source["rerank_score"] is not None

    assert isfinite(
        source["rerank_score"]
    )

    assert source["rerank_rank"] >= 1

    assert (
        source["retrieval_score"]
        == source["score"]
    )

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
        "Rerank score:",
        round(source["rerank_score"], 6)
    )

    print(
        "Rerank rank:",
        source["rerank_rank"]
    )

    print("Content:", source["text"])


print("\nHYBRID AND RERANKING VALIDATION PASSED")


# Test 8: Disabled query rewriting

rag.enable_query_rewriting = False

baseline_query = "What is Machine Learning?"

with patch.object(
    rag.query_rewriter,
    "rewrite"
) as mock_rewrite:

    baseline_result = rag.ask(
        baseline_query,
        top_k=3
    )

    mock_rewrite.assert_not_called()

assert (
    baseline_result["rewritten_query"]
    == baseline_query
)

assert baseline_result["query_changed"] is False

assert (
    baseline_result["query_rewriting_enabled"]
    is False
)

assert baseline_result["answer"].strip()

print("\nDISABLED QUERY REWRITING TEST PASSED")


# Restore query rewriting

rag.enable_query_rewriting = True


# Test 9: Insufficient context

unrelated = rag.ask(
    "Who won the FIFA World Cup in 2018?"
)

print("\nUNRELATED QUESTION RESPONSE:")

print(unrelated["answer"])

assert "sufficient information" in (
    unrelated["answer"].lower()
)

print("\nINSUFFICIENT CONTEXT TEST PASSED")


# Test 10: Empty query validation

try:

    rag.ask("")

except ValueError:

    print("\nEMPTY QUERY TEST PASSED")

else:

    raise AssertionError(
        "Empty query should raise ValueError"
    )


# Test 11: Invalid query type

try:

    rag.ask(None)

except TypeError:

    print("\nINVALID QUERY TYPE TEST PASSED")

else:

    raise AssertionError(
        "Invalid query type should raise TypeError"
    )


print(
    "\nAll query rewriting pipeline tests passed!"
)
