
from core.citation_validator import CitationValidator


print("Initializing Citation Validator Tests...")


validator = CitationValidator()


# Sample retrieved document chunks

results = [

    {

        "text": (
            "Machine Learning allows systems "
            "to learn patterns from data."
        ),

        "metadata": {

            "chunk_id": "chunk-1",

            "source": "ml.txt",

            "page": None
        },

        "rerank_score": 9.17
    },

    {

        "text": (
            "Artificial Intelligence enables "
            "machines to perform intelligent tasks."
        ),

        "metadata": {

            "chunk_id": "chunk-2",

            "source": "ai.pdf",

            "page": 1
        },

        "rerank_score": 8.21
    },

    {

        "text": (
            "Retrieval-Augmented Generation "
            "combines retrieval and generation."
        ),

        "metadata": {

            "chunk_id": "chunk-3",

            "source": "rag.docx",

            "page": None
        },

        "rerank_score": 7.12
    }
]


# Test 1: Valid single citation

answer = (
    "Machine Learning learns patterns "
    "from data [Source 1]."
)

validation = validator.validate(
    answer,
    results
)

assert validation["is_valid"] is True

assert validation["valid_citations"] == [1]

assert validation["invalid_citations"] == []

assert validation["citation_validity_rate"] == 1.0

print("\nSINGLE CITATION TEST PASSED")


# Test 2: Multiple valid citations

multiple = validator.validate(

    "AI and ML are related "
    "[Source 1] [Source 2].",

    results
)

assert multiple["is_valid"] is True

assert multiple["valid_citations"] == [1, 2]

assert multiple["citation_count"] == 2

print("\nMULTIPLE CITATIONS TEST PASSED")


# Test 3: Invalid source identifier

invalid = validator.validate(

    "Machine Learning [Source 99].",

    results
)

assert invalid["is_valid"] is False

assert invalid["invalid_citations"] == [99]

assert (
    "invalid_source_identifiers"
    in invalid["errors"]
)

print("\nINVALID SOURCE TEST PASSED")


# Test 4: Mixed valid and invalid citations

mixed = validator.validate(

    "Machine Learning [Source 1] "
    "[Source 99].",

    results
)

assert mixed["is_valid"] is False

assert mixed["valid_citations"] == [1]

assert mixed["invalid_citations"] == [99]

assert mixed["citation_validity_rate"] == 0.5

print("\nMIXED CITATIONS TEST PASSED")


# Test 5: Zero source identifier

zero = validator.validate(

    "Machine Learning [Source 0].",

    results
)

assert zero["is_valid"] is False

assert zero["invalid_citations"] == [0]

print("\nZERO SOURCE IDENTIFIER TEST PASSED")


# Test 6: Missing citations

missing = validator.validate(

    "Machine Learning learns from data.",

    results
)

assert missing["is_valid"] is False

assert missing["missing_citations"] is True

assert (
    "missing_valid_citations"
    in missing["errors"]
)

print("\nMISSING CITATION TEST PASSED")


# Test 7: Duplicate citations

duplicate = validator.validate(

    "Machine Learning [Source 1]. "
    "It learns patterns [Source 1].",

    results
)

assert duplicate["is_valid"] is True

assert duplicate["citation_count"] == 2

assert duplicate["unique_citation_count"] == 1

assert duplicate["duplicate_citation_count"] == 1

assert duplicate["valid_citations"] == [1]

print("\nDUPLICATE CITATION TEST PASSED")


# Test 8: Malformed citations

for citation in [

    "[Source X]",

    "[Source -1]",

    "[Source 1, 2]",

    "[Source]",

    "[Source 1"
]:

    malformed = validator.validate(

        f"Machine Learning {citation}",

        results
    )

    assert malformed["is_valid"] is False

    assert malformed["malformed_citations"]

    assert (
        "malformed_citations"
        in malformed["errors"]
    )

print("\nMALFORMED CITATION TEST PASSED")


# Test 9: Case-insensitive citations

case_result = validator.validate(

    "Machine Learning [source 1].",

    results
)

assert case_result["is_valid"] is True

assert case_result["valid_citations"] == [1]

print("\nCASE INSENSITIVE CITATION TEST PASSED")


# Test 10: Valid insufficient-context response

abstention = validator.validate(

    validator.INSUFFICIENT_RESPONSE,

    []
)

assert abstention["is_valid"] is True

assert abstention["is_abstention"] is True

assert abstention["missing_citations"] is False

assert abstention["citation_count"] == 0

print("\nVALID ABSTENTION TEST PASSED")


# Test 11: Empty answer

empty = validator.validate(

    "",

    results
)

assert empty["is_valid"] is False

assert "empty_answer" in empty["errors"]

print("\nEMPTY ANSWER TEST PASSED")


# Test 12: Answer without available context

no_context = validator.validate(

    "Machine Learning [Source 1].",

    []
)

assert no_context["is_valid"] is False

assert "no_available_context" in (
    no_context["errors"]
)

print("\nNO CONTEXT TEST PASSED")


# Test 13: Source resolution

resolved = validator.resolve_sources(

    multiple,

    results
)

assert len(resolved) == 2

assert resolved[0]["source_id"] == 1

assert resolved[1]["source_id"] == 2

assert resolved[0]["metadata"]["source"] == (
    "ml.txt"
)

assert resolved[1]["metadata"]["source"] == (
    "ai.pdf"
)

assert resolved[1]["metadata"]["page"] == 1

assert resolved[0]["rerank_score"] == 9.17

print("\nSOURCE RESOLUTION TEST PASSED")


# Test 14: Invalid answer source protection

invalid_sources = validator.resolve_sources(

    mixed,

    results
)

assert invalid_sources == []

print("\nINVALID ANSWER PROTECTION TEST PASSED")


# Test 15: Original results preservation

assert "source_id" not in results[0]

assert results[0]["metadata"]["source"] == (
    "ml.txt"
)

print("\nORIGINAL RESULTS PRESERVATION TEST PASSED")


# Test 16: Optional citation requirement

optional_validator = CitationValidator(

    require_citations=False
)

optional = optional_validator.validate(

    "Machine Learning learns from data.",

    results
)

assert optional["is_valid"] is True

assert optional["missing_citations"] is False

print("\nOPTIONAL CITATION REQUIREMENT TEST PASSED")


# Test 17: Invalid answer type

try:

    validator.validate(

        None,

        results
    )

except TypeError:

    print("\nINVALID ANSWER TYPE TEST PASSED")

else:

    raise AssertionError(
        "Invalid answer type should raise TypeError"
    )


# Display validation summary

print("\nVALID ANSWER SUMMARY")

print("Answer:", answer)

print("Is valid:", validation["is_valid"])

print(
    "Valid citations:",
    validation["valid_citations"]
)

print(
    "Invalid citations:",
    validation["invalid_citations"]
)

print(
    "Citation validity rate:",
    f"{validation['citation_validity_rate']:.2%}"
)


print("\nINVALID ANSWER SUMMARY")

print("Is valid:", mixed["is_valid"])

print(
    "Valid citations:",
    mixed["valid_citations"]
)

print(
    "Invalid citations:",
    mixed["invalid_citations"]
)

print("Errors:", mixed["errors"])

print(
    "Citation validity rate:",
    f"{mixed['citation_validity_rate']:.2%}"
)


print("\nAll citation validator tests passed!")
