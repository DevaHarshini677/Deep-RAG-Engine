
from core.relevance_filter import RelevanceFilter


print("Initializing Relevance Filter Tests...")

relevance_filter = RelevanceFilter(
    threshold=0.0
)


def make_result(chunk_id, text, score):

    return {

        "text": text,

        "metadata": {

            "chunk_id": chunk_id,

            "source": "sample.txt",

            "page": None
        },

        "rerank_score": score
    }


# Actual scores from previous reranker test

results = [

    make_result(
        "1",
        "Machine Learning allows systems "
        "to learn patterns from data.",
        9.171345
    ),

    make_result(
        "2",
        "Deep Learning uses artificial "
        "neural networks.",
        -4.509928
    ),

    make_result(
        "3",
        "Gemini generates responses "
        "using language models.",
        -10.974905
    ),

    make_result(
        "4",
        "FAISS performs efficient "
        "vector similarity search.",
        -11.186119
    ),

    make_result(
        "5",
        "Docker packages applications "
        "into containers.",
        -11.2679
    )
]


# Test 1: Default threshold

assert relevance_filter.get_threshold() == 0.0

print("\nDEFAULT THRESHOLD TEST PASSED")


# Test 2: Individual relevance checking

assert relevance_filter.is_relevant(
    results[0]
) is True

assert relevance_filter.is_relevant(
    results[1]
) is False

print("\nINDIVIDUAL RELEVANCE TEST PASSED")


# Test 3: Filtering

filtered = relevance_filter.filter_results(
    results
)

assert filtered["accepted_count"] == 1

assert filtered["rejected_count"] == 4

assert (
    filtered["accepted"][0]["metadata"]["chunk_id"]
    == "1"
)

print("\nRELEVANCE FILTERING TEST PASSED")


# Test 4: Filtering statistics

assert filtered["total_chunks"] == 5

assert abs(
    filtered["acceptance_rate"] - 0.2
) < 1e-9

assert filtered["threshold"] == 0.0

assert filtered["score_field"] == "rerank_score"

print("\nFILTERING STATISTICS TEST PASSED")


# Test 5: Empty results

empty = relevance_filter.filter_results([])

assert empty["accepted"] == []

assert empty["rejected"] == []

assert empty["total_chunks"] == 0

assert empty["acceptance_rate"] == 0.0

print("\nEMPTY RESULTS TEST PASSED")


# Test 6: All results rejected

strict_filter = RelevanceFilter(
    threshold=10.0
)

strict_result = strict_filter.filter_results(
    results
)

assert strict_result["accepted_count"] == 0

assert strict_result["rejected_count"] == 5

print("\nALL RESULTS REJECTED TEST PASSED")


# Test 7: All results accepted

relaxed_filter = RelevanceFilter(
    threshold=-12.0
)

relaxed_result = relaxed_filter.filter_results(
    results
)

assert relaxed_result["accepted_count"] == 5

assert relaxed_result["rejected_count"] == 0

print("\nALL RESULTS ACCEPTED TEST PASSED")


# Test 8: Threshold boundary

boundary = make_result(
    "6",
    "Boundary score example.",
    0.0
)

assert relevance_filter.is_relevant(
    boundary
) is True

print("\nTHRESHOLD BOUNDARY TEST PASSED")


# Test 9: Missing score

missing_score = {
    "text": "Missing score example.",
    "metadata": {
        "chunk_id": "7"
    }
}

assert relevance_filter.is_relevant(
    missing_score
) is False

print("\nMISSING SCORE TEST PASSED")


# Test 10: Invalid scores

for score in [
    None,
    "invalid",
    float("nan"),
    float("inf"),
    float("-inf")
]:

    invalid = make_result(
        "8",
        "Invalid score example.",
        score
    )

    assert relevance_filter.is_relevant(
        invalid
    ) is False

print("\nINVALID SCORE TEST PASSED")


# Test 11: Original results unchanged

for result in results:

    assert "is_relevant" not in result

    assert "relevance_threshold" not in result

assert results[0]["rerank_score"] == 9.171345

print("\nORIGINAL RESULTS PRESERVATION TEST PASSED")


# Test 12: Configurable score field

semantic_filter = RelevanceFilter(
    threshold=0.5,
    score_field="semantic_score"
)

assert semantic_filter.is_relevant({
    "semantic_score": 0.8
}) is True

assert semantic_filter.is_relevant({
    "semantic_score": 0.2
}) is False

print("\nCONFIGURABLE SCORE FIELD TEST PASSED")


# Test 13: Invalid threshold

for threshold in [
    float("nan"),
    float("inf"),
    float("-inf")
]:

    try:

        RelevanceFilter(
            threshold=threshold
        )

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Invalid threshold should raise ValueError"
        )

print("\nINVALID THRESHOLD TEST PASSED")


# Test 14: Ranking order preservation

accepted_ids = [
    result["metadata"]["chunk_id"]
    for result in relaxed_result["accepted"]
]

original_ids = [
    result["metadata"]["chunk_id"]
    for result in results
]

assert accepted_ids == original_ids

print("\nRANKING ORDER PRESERVATION TEST PASSED")


# Display accepted chunks

print("\nACCEPTED CHUNKS")

for result in filtered["accepted"]:

    print("\nText:", result["text"])

    print(
        "Rerank score:",
        result["rerank_score"]
    )


# Display rejected chunks

print("\nREJECTED CHUNKS")

for result in filtered["rejected"]:

    print("\nText:", result["text"])

    print(
        "Rerank score:",
        result["rerank_score"]
    )


# Display filtering summary

print("\nFILTERING SUMMARY")

print("Threshold:", filtered["threshold"])

print("Total chunks:", filtered["total_chunks"])

print("Accepted:", filtered["accepted_count"])

print("Rejected:", filtered["rejected_count"])

print(
    "Acceptance rate:",
    f"{filtered['acceptance_rate']:.2%}"
)

print("\nAll relevance filter tests passed!")
