
from core.llm import GeminiLLM
from core.query_rewriter import QueryRewriter


print("Initializing Live Query Rewriter...")

llm = GeminiLLM()

rewriter = QueryRewriter(llm)

print("Gemini model:", llm.get_model_name())


# Sample user queries

queries = [

    "Can u tell me what ML is?",

    "how does retrieval augmented generation work",

    "What's the diff between AI and ML?",

    "What is Machine Learning?",

    "explain vector similarty search in FAISS"

]


# Test live query rewriting

results = []

for index, query in enumerate(
    queries,
    start=1
):

    print(f"\nTEST {index}")

    rewritten = rewriter.rewrite(query)

    # Validate rewritten query

    assert isinstance(rewritten, str), (
        "Rewritten query must be a string"
    )

    assert rewritten.strip(), (
        "Rewritten query cannot be empty"
    )

    assert len(rewritten) <= max(
        len(query) * 3,
        300
    ), "Rewritten query is too long"

    changed = (
        rewritten != query
    )

    results.append({
        "original": query,
        "rewritten": rewritten,
        "changed": changed
    })

    print("Original query:", query)

    print("Rewritten query:", rewritten)

    print("Query changed:", changed)

    print("OUTPUT VALIDATION PASSED")


# Test important keyword preservation

faiss_result = results[-1]["rewritten"]

assert "faiss" in faiss_result.lower(), (
    "Important keyword FAISS was lost"
)

print("\nKEYWORD PRESERVATION TEST PASSED")


# Calculate rewriting statistics

total_queries = len(results)

changed_queries = sum(
    result["changed"]
    for result in results
)

unchanged_queries = (
    total_queries - changed_queries
)

assert changed_queries > 0, (
    "No queries were rewritten. "
    "Check Gemini access and fallback warnings."
)


print("\nQUERY REWRITING SUMMARY")

print("Total queries:", total_queries)

print("Rewritten queries:", changed_queries)

print("Unchanged queries:", unchanged_queries)

print("\nAll live query rewriter checks passed!")
