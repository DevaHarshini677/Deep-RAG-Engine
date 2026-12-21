
import math

from core.reranker import Reranker


print("Initializing Cross-Encoder Reranker...")

reranker = Reranker()

print("Model:", reranker.get_model_name())


def make_result(chunk_id, text, score):

    return {
        "text": text,
        "metadata": {
            "chunk_id": chunk_id,
            "source": "sample.txt",
            "page": None
        },
        "score": score
    }


# Sample retrieval results

results = [

    make_result(
        "1",
        "Docker packages applications into containers.",
        0.032
    ),

    make_result(
        "2",
        "Machine Learning allows systems to learn "
        "patterns from data.",
        0.025
    ),

    make_result(
        "3",
        "FAISS performs efficient vector similarity search.",
        0.020
    ),

    make_result(
        "4",
        "Gemini generates responses using language models.",
        0.015
    ),

    make_result(
        "5",
        "Deep Learning uses artificial neural networks.",
        0.010
    )
]


query = "What is Machine Learning?"


# Test 1: Empty results

assert reranker.rerank(query, []) == []

print("\nEMPTY RESULTS TEST PASSED")


# Test 2: Cross-Encoder reranking

reranked = reranker.rerank(
    query,
    results,
    top_k=5
)

assert len(reranked) == 5

assert (
    reranked[0]["metadata"]["chunk_id"]
    == "2"
), "Expected Machine Learning at rank 1"

print("\nCROSS-ENCODER RERANKING TEST PASSED")


# Test 3: Score validation

for result in reranked:

    assert isinstance(
        result["rerank_score"],
        float
    )

    assert math.isfinite(
        result["rerank_score"]
    )

print("\nRERANK SCORE TEST PASSED")


# Test 4: Ranking order

scores = [
    result["rerank_score"]
    for result in reranked
]

assert scores == sorted(
    scores,
    reverse=True
)

print("\nRANKING ORDER TEST PASSED")


# Test 5: Top-K filtering

top_results = reranker.rerank(
    query,
    results,
    top_k=2
)

assert len(top_results) == 2

print("\nTOP-K FILTERING TEST PASSED")


# Test 6: Original score preservation

original_scores = {
    result["metadata"]["chunk_id"]: result["score"]
    for result in results
}

for result in reranked:

    chunk_id = result["metadata"]["chunk_id"]

    assert (
        result["retrieval_score"]
        == original_scores[chunk_id]
    )

    assert (
        result["score"]
        == original_scores[chunk_id]
    )

print("\nORIGINAL SCORE PRESERVATION TEST PASSED")


# Test 7: Rank validation

for rank, result in enumerate(
    reranked,
    start=1
):

    assert result["rerank_rank"] == rank

print("\nRERANK POSITION TEST PASSED")


# Test 8: Original results unchanged

for result in results:

    assert "rerank_score" not in result
    assert "rerank_rank" not in result

print("\nORIGINAL RESULTS PRESERVATION TEST PASSED")


# Test 9: Empty query

try:

    reranker.rerank("", results)

except ValueError:

    print("\nEMPTY QUERY TEST PASSED")

else:

    raise AssertionError(
        "Empty query should raise ValueError"
    )


# Test 10: Invalid top-K

try:

    reranker.rerank(
        query,
        results,
        top_k=0
    )

except ValueError:

    print("\nINVALID TOP-K TEST PASSED")

else:

    raise AssertionError(
        "Invalid top_k should raise ValueError"
    )


# Display results before reranking

print("\nBEFORE RERANKING")

for rank, result in enumerate(
    results,
    start=1
):

    print("\nRank:", rank)
    print("Text:", result["text"])
    print("Retrieval score:", result["score"])


# Display results after reranking

print("\nAFTER RERANKING")

for result in reranked:

    print("\nRank:", result["rerank_rank"])
    print("Text:", result["text"])

    print(
        "Original retrieval score:",
        result["retrieval_score"]
    )

    print(
        "Cross-Encoder score:",
        round(result["rerank_score"], 6)
    )


print("\nAll reranker tests passed!")
