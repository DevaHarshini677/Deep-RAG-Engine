
from core.keyword_search import KeywordSearch


print("Initializing BM25 Keyword Search...")

search_engine = KeywordSearch()


# Test 1: Empty index

assert search_engine.search("Python") == []

print("\nEMPTY INDEX TEST PASSED")


# Sample document chunks

texts = [
    "Python is a popular programming language.",
    "Machine Learning uses algorithms to learn patterns.",
    "FAISS performs efficient vector similarity search.",
    "BM25 ranks documents using keyword relevance.",
    "Docker packages applications into containers.",
    "Gemini generates responses using language models."
]

chunks = []

for index, text in enumerate(texts, start=1):

    chunks.append({
        "text": text,
        "metadata": {
            "chunk_id": str(index),
            "source": "sample.txt",
            "page": None,
            "chunk_number": index
        }
    })


# Test 2: Tokenization

tokens = search_engine.tokenize(
    "Python, FAISS and BM25!"
)

assert tokens == [
    "python",
    "faiss",
    "and",
    "bm25"
]

print("\nTOKENIZATION TEST PASSED")


# Test 3: Index building

count = search_engine.build_index(chunks)

assert count == 6
assert search_engine.get_total_chunks() == 6

print("\nBM25 INDEX BUILDING TEST PASSED")

print("Total indexed chunks:", count)


# Test 4: Keyword retrieval

query = "FAISS vector similarity"

results = search_engine.search(
    query,
    top_k=3
)

assert results

assert "FAISS" in results[0]["text"]

print("\nKEYWORD RETRIEVAL TEST PASSED")

print("Query:", query)

for rank, result in enumerate(
    results,
    start=1
):

    print("\nRank:", rank)
    print("Text:", result["text"])
    print("BM25 Score:", round(result["score"], 4))
    print("Source:", result["metadata"]["source"])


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


# Test 6: Exact keyword matching

bm25_results = search_engine.search("BM25")

assert bm25_results

assert "BM25" in bm25_results[0]["text"]

print("\nEXACT KEYWORD MATCHING TEST PASSED")


# Test 7: Unrelated query

unrelated = search_engine.search(
    "astronaut spaceship"
)

assert unrelated == []

print("\nUNRELATED QUERY TEST PASSED")


# Test 8: Empty query

try:

    search_engine.search("")

except ValueError:

    print("\nEMPTY QUERY TEST PASSED")

else:

    raise AssertionError(
        "Empty query should raise ValueError"
    )


print("\nAll keyword search tests passed!")
