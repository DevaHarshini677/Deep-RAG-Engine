
from core.llm import GeminiLLM
from core.grounding_validator import GroundingValidator


print("Initializing Live Grounding Validator Tests...")


llm = GeminiLLM()

validator = GroundingValidator(llm)


print("\nGemini model:", llm.get_model_name())


sources = [

    {
        "source_id": 1,

        "source": "ml.txt",

        "page": None,

        "text": (
            "Machine Learning is a subset of "
            "Artificial Intelligence that allows "
            "systems to learn patterns from data."
        )
    },

    {
        "source_id": 2,

        "source": "faiss.txt",

        "page": None,

        "text": (
            "FAISS is a library for efficient "
            "similarity search and clustering "
            "of dense vectors."
        )
    },

    {
        "source_id": 3,

        "source": "rag.txt",

        "page": None,

        "text": (
            "Retrieval-Augmented Generation "
            "combines information retrieval "
            "with large language models to "
            "generate context-aware responses."
        )
    }
]


test_cases = [

    {
        "name": "SUPPORTED ANSWER",

        "query": "What is Machine Learning?",

        "answer": (
            "Machine Learning allows systems "
            "to learn patterns from data "
            "[Source 1]."
        ),

        "sources": [sources[0]],

        "expected_grounded": True,

        "required_labels": {"supported"}
    },

    {
        "name": "UNSUPPORTED HISTORICAL CLAIM",

        "query": "When was Machine Learning invented?",

        "answer": (
            "Machine Learning was invented "
            "by Google in 2020 [Source 1]."
        ),

        "sources": [sources[0]],

        "expected_grounded": False,

        "required_labels": {"unsupported"}
    },

    {
        "name": "CONTRADICTED ANSWER",

        "query": "Can Machine Learning learn from data?",

        "answer": (
            "Machine Learning cannot learn "
            "patterns from data [Source 1]."
        ),

        "sources": [sources[0]],

        "expected_grounded": False,

        "required_labels": {"contradicted"}
    },

    {
        "name": "MIXED FACTUAL CLAIMS",

        "query": "Explain Machine Learning.",

        "answer": (
            "Machine Learning learns patterns "
            "from data [Source 1]. "
            "It was invented in 2020 "
            "[Source 1]."
        ),

        "sources": [sources[0]],

        "expected_grounded": False,

        "required_labels": {
            "supported",
            "unsupported"
        }
    },

    {
        "name": "INCORRECT SOURCE ATTRIBUTION",

        "query": "What is FAISS?",

        "answer": (
            "FAISS performs efficient "
            "vector similarity search "
            "[Source 1]."
        ),

        "sources": [sources[0]],

        "expected_grounded": False,

        "required_labels": {"unsupported"}
    },

    {
        "name": "SUPPORTED MULTI-SOURCE ANSWER",

        "query": "Explain Machine Learning and FAISS.",

        "answer": (
            "Machine Learning allows systems "
            "to learn patterns from data "
            "[Source 1]. "
            "FAISS supports efficient "
            "similarity search of dense vectors "
            "[Source 2]."
        ),

        "sources": [
            sources[0],
            sources[1]
        ],

        "expected_grounded": True,

        "required_labels": {"supported"}
    }
]


passed = 0

failed = 0

execution_errors = 0


for index, case in enumerate(
    test_cases,
    start=1
):

    print("\n" + "=" * 60)

    print(
        f"TEST {index}: {case['name']}"
    )

    print("\nQuestion:", case["query"])

    print("\nGenerated answer:", case["answer"])


    result = validator.validate(

        case["query"],

        case["answer"],

        case["sources"]
    )


    print(
        "\nValidation status:",
        result["validation_status"]
    )

    print(
        "Is grounded:",
        result["is_grounded"]
    )

    print(
        "Expected grounded:",
        case["expected_grounded"]
    )

    print(
        "Total claims:",
        result["total_claims"]
    )

    print(
        "Supported claims:",
        result["supported_claims"]
    )

    print(
        "Unsupported claims:",
        result["unsupported_claims"]
    )

    print(
        "Contradicted claims:",
        result["contradicted_claims"]
    )


    score = result["grounding_score"]

    print(
        "Grounding score:",
        f"{score:.2%}"
        if score is not None
        else "N/A"
    )


    print("\nCLAIM-LEVEL ANALYSIS")


    for claim_index, claim in enumerate(
        result["claims"],
        start=1
    ):

        print(
            f"\nClaim {claim_index}:",
            claim["claim"]
        )

        print(
            "Source IDs:",
            claim["source_ids"]
        )

        print(
            "Classification:",
            claim["label"]
        )

        print(
            "Reason:",
            claim["reason"]
        )


    observed_labels = {

        claim["label"]

        for claim in result["claims"]
    }


    # API or parsing failures must not count
    # as successful hallucination detection.

    if result["validation_status"] == "failed":

        execution_errors += 1

        print("\nTEST EXECUTION ERROR")

        print("Error:", result["error"])

        continue


    decision_correct = (

        result["is_grounded"]

        == case["expected_grounded"]
    )


    labels_correct = (

        case["required_labels"]

        .issubset(observed_labels)
    )


    if decision_correct and labels_correct:

        passed += 1

        print("\nTEST PASSED")

    else:

        failed += 1

        print("\nTEST FAILED")

        print(
            "Expected labels:",
            case["required_labels"]
        )

        print(
            "Observed labels:",
            observed_labels
        )


total = len(test_cases)


print("\n" + "=" * 60)

print("LIVE GROUNDING VALIDATION SUMMARY")

print("=" * 60)


print("Total tests:", total)

print("Passed:", passed)

print("Failed:", failed)

print("Execution errors:", execution_errors)

print(
    "Test pass rate:",
    f"{passed / total:.2%}"
)


if passed == total:

    print(
        "\nAll live grounding validator tests passed!"
    )

else:

    print(
        "\nSome live grounding tests require review."
    )


assert passed == total, (
    "Live grounding validation did not "
    "pass all test cases."
)
