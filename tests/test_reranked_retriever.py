
from pathlib import Path
from tempfile import TemporaryDirectory
from math import isfinite

from core.retriever import Retriever


print("Initializing Reranked Retriever...")

retriever = Retriever(
    retrieval_mode="hybrid",
    enable_reranking=True
)


# Test 1: Lazy initialization

assert retriever.reranker is None

print("\nLAZY INITIALIZATION TEST PASSED")


# Test 2: Empty index

assert retriever.retrieve("Machine Learning") == []
assert retriever.reranker is None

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

        "docker.txt": (
            "Docker packages applications "
            "into containers."
        ),

        "gemini.txt": (
            "Gemini generates responses "
            "using language models."
        )
    }


    # Test 3: Multi-document indexing

    for filename, text in documents.items():

        path = Path(directory) / filename

        path.write_text(
            text,
            encoding="utf-8"
        )

        retriever.index_document(path)

    assert retriever.get_total_chunks() == 5

    print("\nDOCUMENT INDEXING TEST PASSED")


    query = "What is Machine Learning?"


    # Test 4: Retrieval without reranking

    original = retriever.retrieve(
        query,
        top_k=5,
        rerank=False
    )

    assert len(original) == 5

    assert retriever.reranker is None

    for result in original:

        assert "rerank_score" not in result

    print("\nSTANDARD RETRIEVAL TEST PASSED")


    # Test 5: Retrieval with reranking

    reranked = retriever.retrieve(
        query,
        top_k=3,
        rerank=True
    )

    assert len(reranked) == 3

    assert retriever.reranker is not None

    assert (
        reranked[0]["metadata"]["source"]
        == "ml.txt"
    )

    print("\nRERANKED RETRIEVAL TEST PASSED")


    # Test 6: Reranking metadata

    for result in reranked:

        assert "rerank_score" in result
        assert "rerank_rank" in result
        assert "retrieval_score" in result
        assert "semantic_score" in result
        assert "keyword_score" in result

        assert isfinite(
            result["rerank_score"]
        )

        assert (
            result["retrieval_score"]
            == result["score"]
        )

    print("\nRERANKING METADATA TEST PASSED")


    # Test 7: Ranking order

    scores = [
        result["rerank_score"]
        for result in reranked
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )

    for rank, result in enumerate(
        reranked,
        start=1
    ):

        assert result["rerank_rank"] == rank

    print("\nRERANKING ORDER TEST PASSED")


    # Test 8: Model reuse

    existing_model = retriever.reranker

    repeated = retriever.retrieve(
        query,
        top_k=2
    )

    assert len(repeated) == 2

    assert retriever.reranker is existing_model

    print("\nMODEL REUSE TEST PASSED")


    # Display original retrieval results

    print("\nBEFORE RERANKING")

    for rank, result in enumerate(
        original,
        start=1
    ):

        print("\nRank:", rank)
        print("Text:", result["text"])
        print("Source:", result["metadata"]["source"])

        print(
            "Retrieval score:",
            round(result["score"], 6)
        )


    # Display reranked results

    print("\nAFTER RERANKING")

    for result in reranked:

        print("\nRank:", result["rerank_rank"])
        print("Text:", result["text"])
        print("Source:", result["metadata"]["source"])

        print(
            "Retrieval score:",
            round(result["retrieval_score"], 6)
        )

        print(
            "Rerank score:",
            round(result["rerank_score"], 6)
        )


print("\nAll reranked retriever tests passed!")
