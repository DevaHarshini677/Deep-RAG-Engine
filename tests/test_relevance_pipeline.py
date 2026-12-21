
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from core.rag_pipeline import RAGPipeline


print("Initializing Relevance Filtering Pipeline...")


# Disable query rewriting for controlled testing
# and reduced Gemini API usage

rag = RAGPipeline(
    enable_query_rewriting=False,
    enable_relevance_filtering=True,
    relevance_threshold=0.0,
    enable_grounding_validation=False
)


# Test 1: Configuration

assert rag.enable_relevance_filtering is True

assert rag.retriever.enable_reranking is True

assert rag.relevance_filter.get_threshold() == 0.0

print("\nCONFIGURATION TEST PASSED")


# Test 2: Empty index API protection

with patch.object(
    rag.llm,
    "generate"
) as mock_generate:

    empty = rag.ask(
        "What is Machine Learning?"
    )

    mock_generate.assert_not_called()

assert empty["candidate_chunks"] == 0

assert empty["accepted_chunks"] == 0

assert empty["rejected_chunks"] == 0

assert empty["sources"] == []

print("\nEMPTY INDEX TEST PASSED")


with TemporaryDirectory() as directory:

    documents = {

        "ml.txt": (
            "Machine Learning allows systems "
            "to learn patterns from data."
        ),

        "dl.txt": (
            "Deep Learning uses artificial "
            "neural networks."
        ),

        "faiss.txt": (
            "FAISS performs efficient "
            "vector similarity search."
        ),

        "gemini.txt": (
            "Gemini generates responses "
            "using language models."
        ),

        "docker.txt": (
            "Docker packages applications "
            "into containers."
        )
    }


    # Test 3: Multi-document indexing

    for filename, text in documents.items():

        path = Path(directory) / filename

        path.write_text(
            text,
            encoding="utf-8"
        )

        rag.index_document(path)

    assert rag.get_total_chunks() == 5

    print("\nDOCUMENT INDEXING TEST PASSED")


    query = "What is Machine Learning?"


    # Test 4: Live answer generation
    # with filtered context

    with patch.object(
        rag.prompt_builder,
        "build_prompt",
        wraps=rag.prompt_builder.build_prompt
    ) as tracked_prompt:

        result = rag.ask(
            query,
            top_k=5
        )

        tracked_prompt.assert_called_once()

        prompt_query, prompt_results = (
            tracked_prompt.call_args.args
        )

        assert prompt_query == query

        assert len(prompt_results) == 1

        assert (
            prompt_results[0]["metadata"]["source"]
            == "ml.txt"
        )

        assert all(
            item["rerank_score"] >= 0.0
            for item in prompt_results
        )

    assert result["candidate_chunks"] == 5

    assert result["accepted_chunks"] == 1

    assert result["rejected_chunks"] == 4

    assert result["retrieved_chunks"] == 1

    assert abs(
        result["acceptance_rate"] - 0.2
    ) < 1e-9

    print("\nRELEVANCE FILTERING INTEGRATION PASSED")

    print("\nQuestion:", result["question"])

    print("\nGenerated Answer:", result["answer"])

    print(
        "\nCandidate chunks:",
        result["candidate_chunks"]
    )

    print(
        "Accepted chunks:",
        result["accepted_chunks"]
    )

    print(
        "Rejected chunks:",
        result["rejected_chunks"]
    )

    print(
        "Acceptance rate:",
        f"{result['acceptance_rate']:.2%}"
    )


    # Test 5: Answer and source citations

    assert "machine learning" in (
        result["answer"].lower()
    )

    assert "sufficient information" not in (
        result["answer"].lower()
    )

    assert result["sources"]

    assert not result["invalid_citations"]

    for source in result["sources"]:

        assert source["source"] == "ml.txt"

        assert source["source_id"] == 1

        assert source["is_relevant"] is True

        assert source["rerank_score"] >= 0.0

        assert source["relevance_threshold"] == 0.0

        print("\nSource:", source["source"])

        print(
            "Rerank score:",
            source["rerank_score"]
        )

        print(
            "Is relevant:",
            source["is_relevant"]
        )

    print("\nFILTERED SOURCE CITATION TEST PASSED")


    # Test 6: Reject all chunks
    # using an intentionally strict threshold

    original_threshold = (
        rag.relevance_filter.threshold
    )

    rag.relevance_filter.threshold = 100.0

    with patch.object(
        rag.llm,
        "generate"
    ) as mock_generate:

        strict_result = rag.ask(
            query,
            top_k=5
        )

        mock_generate.assert_not_called()

    assert strict_result["candidate_chunks"] == 5

    assert strict_result["accepted_chunks"] == 0

    assert strict_result["rejected_chunks"] == 5

    assert strict_result["sources"] == []

    assert "sufficient information" in (
        strict_result["answer"].lower()
    )

    print("\nALL CHUNKS REJECTED TEST PASSED")

    print("\nANSWER GENERATION API PROTECTION PASSED")


    # Restore original threshold

    rag.relevance_filter.threshold = (
        original_threshold
    )


    # Test 7: Unrelated question

    unrelated_query = (
        "Who won the FIFA World Cup in 2018?"
    )

    with patch.object(
        rag.llm,
        "generate"
    ) as mock_generate:

        unrelated = rag.ask(
            unrelated_query,
            top_k=5
        )

        mock_generate.assert_not_called()

    assert unrelated["accepted_chunks"] == 0

    assert unrelated["rejected_chunks"] == 5

    assert unrelated["sources"] == []

    assert "sufficient information" in (
        unrelated["answer"].lower()
    )

    print("\nUNRELATED QUESTION TEST PASSED")

    print("\nResponse:", unrelated["answer"])

    print(
        "Rejected chunks:",
        unrelated["rejected_chunks"]
    )


    # Test 8: Disable relevance filtering

    rag.enable_relevance_filtering = False

    with patch.object(
        rag.llm,
        "generate",
        return_value="Machine Learning [Source 1]."
    ):

        with patch.object(
            rag.relevance_filter,
            "filter_results"
        ) as mock_filter:

            baseline = rag.ask(
                query,
                top_k=5
            )

            mock_filter.assert_not_called()

    assert baseline["candidate_chunks"] == 5

    assert baseline["accepted_chunks"] == 5

    assert baseline["rejected_chunks"] == 0

    assert baseline["acceptance_rate"] == 1.0

    assert (
        baseline["relevance_filtering_enabled"]
        is False
    )

    assert baseline["relevance_threshold"] is None

    print("\nDISABLED FILTERING TEST PASSED")


# Test 9: Invalid configuration

try:

    RAGPipeline(
        enable_reranking=False,
        enable_relevance_filtering=True
    )

except ValueError:

    print("\nINVALID CONFIGURATION TEST PASSED")

else:

    raise AssertionError(
        "Filtering without reranking should fail"
    )


# Test 10: Automatic filtering configuration

baseline_rag = RAGPipeline(
    enable_reranking=False,
    enable_query_rewriting=False
)

assert (
    baseline_rag.enable_relevance_filtering
    is False
)

print("\nAUTOMATIC CONFIGURATION TEST PASSED")


print("\nAll relevance pipeline tests passed!")
