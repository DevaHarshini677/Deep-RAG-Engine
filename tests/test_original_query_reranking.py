from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from core.rag_pipeline import RAGPipeline


print("Initializing Original Query Reranking Tests...")


pipeline = RAGPipeline(
    retrieval_mode="hybrid",
    enable_reranking=True,
    enable_query_rewriting=True,
    enable_relevance_filtering=False,
    enable_citation_validation=True,
    enable_grounding_validation=False
)


original_query = (
    "What technologies are used in the "
    "career placement prediction system?"
)

rewritten_query = (
    "career placement prediction technologies"
)


with TemporaryDirectory() as temp_dir:

    file_path = Path(temp_dir) / "placement.txt"

    file_path.write_text(
        "The Career Placement Prediction System "
        "uses React.js, Flask, Python and REST APIs.",
        encoding="utf-8"
    )

    pipeline.index_document(file_path)


# Test 1: Verify separate retrieval and reranking queries

with patch.object(
    pipeline.query_rewriter,
    "rewrite",
    return_value=rewritten_query
), patch.object(
    pipeline.retriever,
    "hybrid_retrieve",
    wraps=pipeline.retriever.hybrid_retrieve
) as mock_retrieval, patch.object(
    pipeline.retriever,
    "rerank_results",
    wraps=pipeline.retriever.rerank_results
) as mock_reranking, patch.object(
    pipeline.llm,
    "generate",
    return_value=(
        "The system uses React.js, Flask, "
        "Python and REST APIs [Source 1]."
    )
):

    result = pipeline.ask(
        original_query,
        top_k=1
    )

    mock_retrieval.assert_called_once()

    mock_reranking.assert_called_once()

    retrieval_input = (
        mock_retrieval.call_args.args[0]
    )

    reranking_input = (
        mock_reranking.call_args.args[0]
    )

    assert retrieval_input == rewritten_query

    assert reranking_input == original_query

    assert result["query_changed"] is True

    assert result["answer_status"] == "citation_validated"

    assert len(result["sources"]) == 1

    print("\nSEPARATE QUERY ROUTING TEST PASSED")

    print("\nRetrieval query:")
    print(retrieval_input)

    print("\nReranking query:")
    print(reranking_input)

    print("\nReranking score:")
    print(result["sources"][0]["rerank_score"])


# Test 2: Backward compatibility

with patch.object(
    pipeline.retriever,
    "rerank_results",
    wraps=pipeline.retriever.rerank_results
) as mock_reranking:

    results = pipeline.retriever.retrieve(
        original_query,
        top_k=1
    )

    assert len(results) == 1

    mock_reranking.assert_called_once()

    assert (
        mock_reranking.call_args.args[0]
        == original_query
    )

    print("\nBACKWARD COMPATIBILITY TEST PASSED")


# Test 3: Reranking disabled

with patch.object(
    pipeline.retriever,
    "rerank_results"
) as mock_reranking:

    results = pipeline.retriever.retrieve(
        rewritten_query,
        top_k=1,
        rerank=False,
        rerank_query=original_query
    )

    assert len(results) == 1

    mock_reranking.assert_not_called()

    print("\nRERANKING DISABLED TEST PASSED")


print("\nAll original query reranking tests passed!")