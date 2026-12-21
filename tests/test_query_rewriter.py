
from core.query_rewriter import QueryRewriter


print("Initializing Query Rewriter Tests...")


# Mock LLM for testing without API calls

class MockLLM:

    def __init__(self, response):

        self.response = response

        self.last_prompt = None

    def generate(self, prompt):

        self.last_prompt = prompt

        return self.response


# Mock LLM that simulates API failure

class FailingLLM:

    def generate(self, prompt):

        raise RuntimeError(
            "Simulated API failure"
        )


mock_llm = MockLLM(
    "What is Machine Learning (ML)?"
)

rewriter = QueryRewriter(mock_llm)


# Test 1: Query normalization

normalized = rewriter.normalize_query(
    "   What   is   Machine Learning?   "
)

assert normalized == (
    "What is Machine Learning?"
)

print("\nQUERY NORMALIZATION TEST PASSED")


# Test 2: Prompt construction

prompt = rewriter.build_prompt(
    "Can u tell me what ML is?"
)

assert "Can u tell me what ML is?" in prompt

assert "Preserve the original meaning" in prompt

assert "Do not answer the question" in prompt

print("\nPROMPT CONSTRUCTION TEST PASSED")


# Test 3: Query rewriting

original_query = (
    "Can u tell me what ML is?"
)

rewritten_query = rewriter.rewrite(
    original_query
)

assert rewritten_query == (
    "What is Machine Learning (ML)?"
)

print("\nQUERY REWRITING TEST PASSED")

print("Original query:", original_query)

print("Rewritten query:", rewritten_query)


# Test 4: Response cleaning

cleaned = rewriter.clean_response(
    'Rewritten Query: "What is FAISS?"'
)

assert cleaned == "What is FAISS?"

print("\nRESPONSE CLEANING TEST PASSED")


# Test 5: Already clear query

clear_query = "What is Machine Learning?"

clear_rewriter = QueryRewriter(
    MockLLM(clear_query)
)

assert clear_rewriter.rewrite(
    clear_query
) == clear_query

print("\nCLEAR QUERY PRESERVATION TEST PASSED")


# Test 6: Empty LLM response fallback

empty_rewriter = QueryRewriter(
    MockLLM("")
)

assert empty_rewriter.rewrite(
    clear_query
) == clear_query

print("\nEMPTY RESPONSE FALLBACK TEST PASSED")


# Test 7: API failure fallback

failing_rewriter = QueryRewriter(
    FailingLLM()
)

assert failing_rewriter.rewrite(
    clear_query
) == clear_query

print("\nAPI FAILURE FALLBACK TEST PASSED")


# Test 8: Excessive response length

long_rewriter = QueryRewriter(
    MockLLM("word " * 1000)
)

assert long_rewriter.rewrite(
    clear_query
) == clear_query

print("\nRESPONSE LENGTH PROTECTION TEST PASSED")


# Test 9: Empty query

try:

    rewriter.rewrite("")

except ValueError:

    print("\nEMPTY QUERY TEST PASSED")

else:

    raise AssertionError(
        "Empty query should raise ValueError"
    )


# Test 10: Whitespace-only query

try:

    rewriter.rewrite("    ")

except ValueError:

    print("\nWHITESPACE QUERY TEST PASSED")

else:

    raise AssertionError(
        "Whitespace query should raise ValueError"
    )


# Test 11: Invalid query type

try:

    rewriter.rewrite(None)

except TypeError:

    print("\nINVALID QUERY TYPE TEST PASSED")

else:

    raise AssertionError(
        "Invalid query type should raise TypeError"
    )


print("\nAll query rewriter tests passed!")
