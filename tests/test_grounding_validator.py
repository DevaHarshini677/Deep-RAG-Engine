
import json

from core.grounding_validator import GroundingValidator


print("Initializing Grounding Validator Tests...")


class MockLLM:

    def __init__(self, response):

        self.response = response

        self.last_prompt = None

        self.calls = 0

    def generate(self, prompt):

        self.last_prompt = prompt

        self.calls += 1

        return self.response


class FailingLLM:

    def generate(self, prompt):

        raise RuntimeError(
            "Simulated API failure"
        )


sources = [

    {

        "source_id": 1,

        "text": (
            "Machine Learning allows systems "
            "to learn patterns from data."
        ),

        "source": "ml.txt",

        "page": None
    }
]


query = "What is Machine Learning?"


def make_claim(
    claim,
    label,
    source_ids=None
):

    if source_ids is None:

        source_ids = [1]

    return {

        "claim": claim,

        "source_ids": source_ids,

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


# Test 1: Prompt construction

mock_llm = MockLLM(
    make_response([supported_claim])
)

validator = GroundingValidator(
    mock_llm
)

prompt = validator.build_prompt(

    query,

    "Machine Learning learns from data [Source 1].",

    sources
)

assert query in prompt

assert sources[0]["text"] in prompt

assert "Do not use external knowledge" in prompt

print("\nPROMPT CONSTRUCTION TEST PASSED")


# Test 2: Fully supported answer

supported = validator.validate(

    query,

    "Machine Learning learns patterns "
    "from data [Source 1].",

    sources
)

assert supported["is_grounded"] is True

assert supported["grounding_score"] == 1.0

assert supported["supported_claims"] == 1

assert supported["validation_status"] == "grounded"

print("\nSUPPORTED ANSWER TEST PASSED")


# Test 3: Unsupported answer

unsupported_validator = GroundingValidator(

    MockLLM(
        make_response([unsupported_claim])
    )
)

unsupported = unsupported_validator.validate(

    query,

    "Machine Learning was invented "
    "in 2020 [Source 1].",

    sources
)

assert unsupported["is_grounded"] is False

assert unsupported["unsupported_claims"] == 1

assert unsupported["grounding_score"] == 0.0

print("\nUNSUPPORTED ANSWER TEST PASSED")


# Test 4: Contradicted answer

contradicted_validator = GroundingValidator(

    MockLLM(
        make_response([contradicted_claim])
    )
)

contradicted = contradicted_validator.validate(

    query,

    "Machine Learning cannot learn "
    "from data [Source 1].",

    sources
)

assert contradicted["is_grounded"] is False

assert contradicted["contradicted_claims"] == 1

assert contradicted["grounding_score"] == 0.0

print("\nCONTRADICTED ANSWER TEST PASSED")


# Test 5: Mixed factual claims

mixed_validator = GroundingValidator(

    MockLLM(
        make_response([

            supported_claim,

            unsupported_claim,

            contradicted_claim
        ])
    )
)

mixed = mixed_validator.validate(

    query,

    "Machine Learning learns from data "
    "[Source 1]. It was invented in 2020 "
    "[Source 1]. It cannot learn from data "
    "[Source 1].",

    sources
)

assert mixed["is_grounded"] is False

assert mixed["total_claims"] == 3

assert mixed["supported_claims"] == 1

assert mixed["unsupported_claims"] == 1

assert mixed["contradicted_claims"] == 1

assert abs(
    mixed["grounding_score"] - 1 / 3
) < 1e-9

print("\nMIXED CLAIMS TEST PASSED")


# Test 6: Markdown JSON response

fenced_response = (

    "```json\n"

    + make_response([supported_claim])

    + "\n```"
)

fenced_validator = GroundingValidator(

    MockLLM(fenced_response)
)

fenced = fenced_validator.validate(

    query,

    "Machine Learning learns from data [Source 1].",

    sources
)

assert fenced["is_grounded"] is True

print("\nMARKDOWN JSON PARSING TEST PASSED")


# Test 7: Invalid JSON

invalid_json_validator = GroundingValidator(

    MockLLM("Invalid JSON response")
)

invalid_json = invalid_json_validator.validate(

    query,

    "Machine Learning [Source 1].",

    sources
)

assert invalid_json["is_grounded"] is False

assert invalid_json["validation_status"] == "failed"

assert invalid_json["grounding_score"] is None

print("\nINVALID JSON PROTECTION TEST PASSED")


# Test 8: Empty claims

empty_claims_validator = GroundingValidator(

    MockLLM(
        make_response([])
    )
)

empty_claims = empty_claims_validator.validate(

    query,

    "Machine Learning [Source 1].",

    sources
)

assert empty_claims["is_grounded"] is False

assert empty_claims["validation_status"] == "failed"

print("\nEMPTY CLAIMS PROTECTION TEST PASSED")


# Test 9: Invalid grounding label

invalid_label = make_claim(

    "Machine Learning learns from data.",

    "unknown"
)

invalid_label_validator = GroundingValidator(

    MockLLM(
        make_response([invalid_label])
    )
)

label_result = invalid_label_validator.validate(

    query,

    "Machine Learning [Source 1].",

    sources
)

assert label_result["validation_status"] == "failed"

print("\nINVALID LABEL PROTECTION TEST PASSED")


# Test 10: Invalid evidence identifier

invalid_source = make_claim(

    "Machine Learning learns from data.",

    "supported",

    [99]
)

invalid_source_validator = GroundingValidator(

    MockLLM(
        make_response([invalid_source])
    )
)

source_result = invalid_source_validator.validate(

    query,

    "Machine Learning [Source 1].",

    sources
)

assert source_result["is_grounded"] is False

assert source_result["validation_status"] == "failed"

print("\nINVALID EVIDENCE SOURCE TEST PASSED")


# Test 11: Supported claim without evidence

missing_evidence = make_claim(

    "Machine Learning learns from data.",

    "supported",

    []
)

missing_evidence_validator = GroundingValidator(

    MockLLM(
        make_response([missing_evidence])
    )
)

missing_result = missing_evidence_validator.validate(

    query,

    "Machine Learning [Source 1].",

    sources
)

assert missing_result["validation_status"] == "failed"

print("\nMISSING CLAIM EVIDENCE TEST PASSED")


# Test 12: No cited evidence

no_evidence_llm = MockLLM(

    make_response([supported_claim])
)

no_evidence_validator = GroundingValidator(

    no_evidence_llm
)

no_evidence = no_evidence_validator.validate(

    query,

    "Machine Learning learns from data.",

    []
)

assert no_evidence["is_grounded"] is False

assert no_evidence["error"] == "no_cited_evidence"

assert no_evidence_llm.calls == 0

print("\nNO EVIDENCE API PROTECTION TEST PASSED")


# Test 13: API failure

failing_validator = GroundingValidator(

    FailingLLM()
)

failure = failing_validator.validate(

    query,

    "Machine Learning [Source 1].",

    sources
)

assert failure["is_grounded"] is False

assert failure["validation_status"] == "failed"

assert failure["grounding_score"] is None

print("\nAPI FAILURE PROTECTION TEST PASSED")


# Test 14: Empty answer

empty_answer = validator.validate(

    query,

    "",

    sources
)

assert empty_answer["is_grounded"] is False

assert empty_answer["error"] == "empty_answer"

print("\nEMPTY ANSWER TEST PASSED")


# Test 15: Empty query

try:

    validator.validate(

        "",

        "Machine Learning [Source 1].",

        sources
    )

except ValueError:

    print("\nEMPTY QUERY TEST PASSED")

else:

    raise AssertionError(
        "Empty query should raise ValueError"
    )


# Test 16: Invalid answer type

try:

    validator.validate(

        query,

        None,

        sources
    )

except TypeError:

    print("\nINVALID ANSWER TYPE TEST PASSED")

else:

    raise AssertionError(
        "Invalid answer type should raise TypeError"
    )


# Display supported answer summary

print("\nSUPPORTED ANSWER SUMMARY")

print("Is grounded:", supported["is_grounded"])

print("Total claims:", supported["total_claims"])

print(
    "Supported claims:",
    supported["supported_claims"]
)

print(
    "Grounding score:",
    f"{supported['grounding_score']:.2%}"
)


# Display mixed answer summary

print("\nMIXED ANSWER SUMMARY")

print("Is grounded:", mixed["is_grounded"])

print("Total claims:", mixed["total_claims"])

print("Supported claims:", mixed["supported_claims"])

print(
    "Unsupported claims:",
    mixed["unsupported_claims"]
)

print(
    "Contradicted claims:",
    mixed["contradicted_claims"]
)

print(
    "Grounding score:",
    f"{mixed['grounding_score']:.2%}"
)


print("\nAll grounding validator tests passed!")
