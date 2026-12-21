
from math import isclose

from core.hybrid_search import HybridSearch
from core.keyword_search import KeywordSearch


print("Initializing Hybrid Search...")

hybrid = HybridSearch(rrf_k=60)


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


# Sample semantic results

semantic_results = [

    make_result(
        "1",
        "Machine Learning learns patterns from data.",
        0.92
    ),

    make_result(
        "2",
        "FAISS performs vector similarity search.",
        0.85
    ),

    make_result(
        "3",
        "Deep Learning uses neural networks.",
        0.78
    )
]


# Sample keyword results

keyword_results = [

    make_result(
        "2",
        "FAISS performs vector similarity search.",
        4.50
    ),

    make_result(
        "4",
        "BM25 performs keyword search.",
        3.20
    ),

    make_result(
        "1",
        "Machine Learning learns patterns from data.",
        2.10
    )
]


# Test 1: Empty results

assert hybrid.fuse([], []) == []

print("\nEMPTY RESULTS TEST PASSED")


# Test 2: Hybrid fusion

results = hybrid.fuse(
    semantic_results,
    keyword_results,
    top_k=4
)

assert len(results) == 4

assert results[0]["metadata"]["chunk_id"] == "2"

print("\nHYBRID FUSION TEST PASSED")


# Test 3: RRF score calculation

expected_score = (
    1 / (60 + 2)
    + 1 / (60 + 1)
)

assert isclose(
    results[0]["score"],
    expected_score
)

print("\nRRF SCORE TEST PASSED")


# Test 4: Duplicate removal

chunk_ids = [
    result["metadata"]["chunk_id"]
    for result in results
]

assert len(chunk_ids) == len(set(chunk_ids))

print("\nDUPLICATE REMOVAL TEST PASSED")


# Test 5: Ranking order

scores = [
    result["score"]
    for result in results
]

assert scores == sorted(
    scores,
    reverse=True
)

print("\nRANKING TEST PASSED")


# Test 6: Top-K filtering

top_results = hybrid.fuse(
    semantic_results,
    keyword_results,
    top_k=2
)

assert len(top_results) == 2

print("\nTOP-K FILTERING TEST PASSED")


# Test 7: Single retrieval method

semantic_only = hybrid.fuse(
    semantic_results,
    [],
    top_k=3
)

assert len(semantic_only) == 3

assert (
    semantic_only[0]["metadata"]["chunk_id"]
    == "1"
)

print("\nSINGLE RETRIEVAL METHOD TEST PASSED")


# Test 8: Metadata and original scores

assert results[0]["semantic_rank"] == 2
assert results[0]["keyword_rank"] == 1

assert results[0]["semantic_score"] == 0.85
assert results[0]["keyword_score"] == 4.50

print("\nMETADATA AND SCORE TEST PASSED")


# Test 9: Small corpus BM25

keyword_engine = KeywordSearch()

keyword_engine.build_index([
    make_result(
        "5",
        "FAISS performs vector search.",
        0
    )
])

assert keyword_engine.search("FAISS")

assert keyword_engine.search("astronaut") == []

print("\nSMALL CORPUS BM25 TEST PASSED")


# Display final hybrid results

print("\nFINAL HYBRID SEARCH RESULTS")

for rank, result in enumerate(
    results,
    start=1
):

    print("\nRank:", rank)
    print("Text:", result["text"])

    print(
        "RRF Score:",
        round(result["score"], 6)
    )

    print(
        "Semantic Rank:",
        result["semantic_rank"]
    )

    print(
        "Keyword Rank:",
        result["keyword_rank"]
    )


print("\nAll hybrid search tests passed!")
