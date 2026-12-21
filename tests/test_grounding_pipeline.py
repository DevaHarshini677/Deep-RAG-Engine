
import json

from unittest.mock import patch

from core.rag_pipeline import RAGPipeline


print("Initializing Grounding Pipeline Tests...")


rag = RAGPipeline(
    enable_query_rewriting=False,
    enable_grounding_validation=True
)


query = "What is Machine Learning?"


supported_answer = (
    "Machine Learning allows systems "
    "to learn patterns from data [Source 1]."
)


unsupported_answer = (
    "Machine Learning was invented "
    "by Google in 2020 [Source 1]."
)


contradicted_answer = (
    "Machine Learning cannot learn "
    "patterns from data [Source 1]."
)


def make_claim(claim, label):

    return {
        "claim": claim,
        "source_ids": [1],
        "label": label,
        "reason": "Simulated evidence assessment"
    }


def make_response(claims):

    return json.dumps({
        "claims": claims
    })


supported_claim = make_claim(
    "Machine Learning learns patterns from data.",
    "supported"
)


unsupported_claim = make_claim(
    "Machine Learning was invented in 2020.",
    "unsupported"
)


contradicted_claim = make_claim(
    "Machine Learning cannot learn from data.",
    "contradicted"
)


# Test 1: Configuration

assert rag.enable_grounding_validation is True

assert rag.enable_citation_validation is True

assert rag.grounding_validator.llm is rag.llm

print("\nCONFIGURATION TEST PASSED")


# Test 2: Empty index protection

with patch.object(
    rag.llm,
    "generate"
) as mock_generate:

    empty = rag.ask(query)

    mock_generate.assert_not_called()

assert empty["answer_status"] == (
    "insufficient_context"
)

assert empty["grounding_validation"] is None

assert empty["grounding_score"] is None

assert not empty["grounding_validation_applied"]

print("\nEMPTY INDEX PROTECTION TEST PASSED")


# Test 3: Document indexing

count = rag.index_document(
    "data/documents/sample.txt"
)

assert count > 0

print("\nDOCUMENT INDEXING TEST PASSED")

print("Total indexed chunks:", count)


# Test 4: Live answer and grounding validation

live = rag.ask(query)

assert live["answer_status"] == (
    "grounding_validated"
)

assert live["citation_validation"]["is_valid"]

assert live["grounding_validation"]["is_grounded"]

assert live["grounding_validation_applied"]

assert live["grounding_score"] == 1.0

assert live["sources"]

print("\nLIVE GROUNDING VALIDATION TEST PASSED")

print("\nQuestion:", live["question"])

print("\nAnswer:", live["answer"])

print("Answer status:", live["answer_status"])

print(
    "Grounding score:",
    f"{live['grounding_score']:.2%}"
)

print("\nCLAIM-LEVEL ANALYSIS")

for claim in live["grounding_validation"]["claims"]:

    print("\nClaim:", claim["claim"])

    print("Label:", claim["label"])

    print("Source IDs:", claim["source_ids"])

    print("Reason:", claim["reason"])


# Test 5: Supported answer with mock LLM

with patch.object(
    rag.llm,
    "generate",
    side_effect=[
        supported_answer,
        make_response([supported_claim])
    ]
) as mock_generate:

    supported = rag.ask(query)

    assert mock_generate.call_count == 2

assert supported["answer"] == supported_answer

assert supported["answer_status"] == (
    "grounding_validated"
)

assert supported["grounding_score"] == 1.0

assert supported["sources"]

print("\nSUPPORTED ANSWER TEST PASSED")


# Test 6: Unsupported answer protection

with patch.object(
    rag.llm,
    "generate",
    side_effect=[
        unsupported_answer,
        make_response([unsupported_claim])
    ]
):

    unsupported = rag.ask(query)

assert unsupported["answer_status"] == (
    "grounding_validation_failed"
)

assert unsupported["answer"] == (
    rag.GROUNDING_FAILURE_RESPONSE
)

assert unsupported["sources"] == []

assert unsupported["grounding_score"] == 0.0

assert unsupported["citation_validation"]["is_valid"]

assert (
    unsupported["grounding_validation"]
    ["unsupported_claims"] == 1
)

print("\nUNSUPPORTED ANSWER PROTECTION TEST PASSED")


# Test 7: Contradicted answer protection

with patch.object(
    rag.llm,
    "generate",
    side_effect=[
        contradicted_answer,
        make_response([contradicted_claim])
    ]
):

    contradicted = rag.ask(query)

assert contradicted["answer_status"] == (
    "grounding_validation_failed"
)

assert contradicted["sources"] == []

assert (
    contradicted["grounding_validation"]
    ["contradicted_claims"] == 1
)

print("\nCONTRADICTED ANSWER PROTECTION TEST PASSED")


# Test 8: Mixed claims protection

mixed_answer = (
    supported_answer
    + " It was invented in 2020 [Source 1]."
)

with patch.object(
    rag.llm,
    "generate",
    side_effect=[
        mixed_answer,
        make_response([
            supported_claim,
            unsupported_claim
        ])
    ]
):

    mixed = rag.ask(query)

assert mixed["answer_status"] == (
    "grounding_validation_failed"
)

assert mixed["grounding_score"] == 0.5

assert mixed["sources"] == []

print("\nMIXED CLAIMS PROTECTION TEST PASSED")


# Test 9: Invalid citation API protection

with patch.object(
    rag.llm,
    "generate",
    return_value=(
        "Machine Learning [Source 99]."
    )
) as mock_generate:

    invalid = rag.ask(query)

    assert mock_generate.call_count == 1

assert invalid["answer_status"] == (
    "citation_validation_failed"
)

assert invalid["grounding_validation"] is None

assert not invalid["grounding_validation_applied"]

print("\nINVALID CITATION API PROTECTION TEST PASSED")


# Test 10: Abstention protection

with patch.object(
    rag.llm,
    "generate",
    return_value=(
        rag.citation_validator
        .INSUFFICIENT_RESPONSE
    )
) as mock_generate:

    abstention = rag.ask(query)

    assert mock_generate.call_count == 1

assert abstention["answer_status"] == (
    "insufficient_context"
)

assert abstention["grounding_validation"] is None

print("\nABSTENTION API PROTECTION TEST PASSED")


# Test 11: Invalid grounding JSON

with patch.object(
    rag.llm,
    "generate",
    side_effect=[
        supported_answer,
        "Invalid JSON response"
    ]
):

    invalid_json = rag.ask(query)

assert invalid_json["answer_status"] == (
    "grounding_validation_error"
)

assert invalid_json["answer"] == (
    rag.GROUNDING_ERROR_RESPONSE
)

assert invalid_json["sources"] == []

assert invalid_json["grounding_score"] is None

print("\nINVALID JSON PROTECTION TEST PASSED")


# Test 12: Grounding API failure

with patch.object(
    rag.llm,
    "generate",
    side_effect=[
        supported_answer,
        RuntimeError("Simulated API failure")
    ]
):

    failure = rag.ask(query)

assert failure["answer_status"] == (
    "grounding_validation_error"
)

assert failure["sources"] == []

assert failure["grounding_score"] is None

print("\nGROUNDING API FAILURE TEST PASSED")


# Test 13: Disabled grounding validation

rag.enable_grounding_validation = False

with patch.object(
    rag.llm,
    "generate",
    return_value=supported_answer
) as mock_generate:

    baseline = rag.ask(query)

    assert mock_generate.call_count == 1

assert baseline["answer_status"] == (
    "citation_validated"
)

assert baseline["grounding_validation"] is None

assert not baseline["grounding_validation_applied"]

assert baseline["sources"]

rag.enable_grounding_validation = True

print("\nDISABLED GROUNDING TEST PASSED")


# Test 14: Relevance filtering compatibility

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

assert rejected["answer_status"] == (
    "insufficient_context"
)

assert rejected["accepted_chunks"] == 0

assert rejected["grounding_validation"] is None

rag.relevance_filter.threshold = (
    original_threshold
)

print("\nRELEVANCE FILTER COMPATIBILITY TEST PASSED")


# Test 15: Invalid configuration

try:

    RAGPipeline(
        enable_citation_validation=False,
        enable_grounding_validation=True
    )

except ValueError:

    print("\nINVALID CONFIGURATION TEST PASSED")

else:

    raise AssertionError(
        "Grounding requires citation validation"
    )


# Test 16: Automatic configuration

baseline_rag = RAGPipeline(
    enable_citation_validation=False,
    enable_query_rewriting=False
)

assert (
    baseline_rag.enable_grounding_validation
    is False
)

print("\nAUTOMATIC CONFIGURATION TEST PASSED")


print("\nAll grounding pipeline tests passed!")
