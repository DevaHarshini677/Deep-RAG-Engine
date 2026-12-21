
from core.rag_pipeline import RAGPipeline


print("Initializing Deep RAG Engine...")

rag = RAGPipeline()


# Test empty index handling

empty_result = rag.ask(
    "What is machine learning?"
)

assert empty_result["retrieved_chunks"] == 0
assert empty_result["sources"] == []
assert "sufficient information" in (
    empty_result["answer"]
)

print("\nEMPTY INDEX TEST PASSED")


# Test document indexing

count = rag.index_document(
    "data/documents/sample.txt"
)

assert count > 0
assert rag.get_total_chunks() == count

print("\nDOCUMENT INDEXING TEST PASSED")
print("Total indexed chunks:", count)


# Test complete question answering

query = "What is Machine Learning?"

result = rag.ask(query, top_k=3)

assert result["question"] == query
assert result["answer"].strip()
assert result["retrieved_chunks"] > 0

print("\nRAG ANSWER GENERATION TEST PASSED")

print("\nQuestion:")
print(result["question"])

print("\nGenerated Answer:")
print(result["answer"])


# Test source citations

assert result["sources"], (
    "No valid source citations returned"
)

assert not result["invalid_citations"], (
    "Invalid citation identifiers detected"
)

print("\nSOURCE CITATION TEST PASSED")

print("\nSources:")

for source in result["sources"]:

    print("\nSource ID:", source["source_id"])
    print("Document:", source["source"])
    print("Page:", source["page"])
    print("Similarity:", round(source["score"], 4))
    print("Content:", source["text"])


# Test unrelated question

unrelated = rag.ask(
    "Who won the FIFA World Cup in 2018?"
)

print("\nUNRELATED QUESTION RESPONSE:")
print(unrelated["answer"])

assert "sufficient information" in (
    unrelated["answer"].lower()
), "Expected insufficient-context response"

print("\nINSUFFICIENT CONTEXT TEST PASSED")


# Test empty query

try:

    rag.ask("")

except ValueError:

    print("\nEMPTY QUERY TEST PASSED")

else:

    raise AssertionError(
        "Empty query should raise ValueError"
    )


print("\nAll RAG pipeline tests passed!")
