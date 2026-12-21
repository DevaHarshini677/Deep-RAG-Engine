
from tempfile import TemporaryDirectory

from core.retriever import Retriever


print("Initializing Deep RAG Engine...")

retriever = Retriever(
    chunk_size=10,
    overlap=2,
    chunking_method="fixed",
    enable_duplicate_detection=False
)
# Test single document indexing

count = retriever.index_document(
    "data/documents/sample.txt"
)

assert count == 6

assert retriever.get_total_chunks() == count

print("\nSINGLE DOCUMENT INDEXING TEST PASSED")
print("Total chunks:", count)


# Test multi-document indexing

pdf_count = retriever.index_document(
    "data/documents/sample.pdf"
)

docx_count = retriever.index_document(
    "data/documents/sample.docx"
)

assert pdf_count == 2
assert docx_count == 2

assert retriever.get_total_chunks() == 10

print("\nMULTI-DOCUMENT INDEXING TEST PASSED")
print("Total indexed chunks:",
      retriever.get_total_chunks())


# Test semantic retrieval

query = "What is retrieval augmented generation?"

results = retriever.retrieve(
    query,
    top_k=3
)

assert len(results) == 3

assert "retrieval-augmented generation" in (
    results[0]["text"].lower()
)

print("\nSEMANTIC RETRIEVAL TEST PASSED")
print("Query:", query)

for rank, result in enumerate(results, start=1):

    print(f"\nRank: {rank}")
    print("Text:", result["text"])
    print("Score:", round(result["score"], 4))
    print("Source:", result["metadata"]["source"])
    print("Page:", result["metadata"]["page"])


# Test index persistence

with TemporaryDirectory() as directory:

    retriever.save_index(directory)

    restored = Retriever(
        chunk_size=10,
        overlap=2
    )

    restored.load_index(directory)

    assert restored.get_total_chunks() == 10

    restored_results = restored.retrieve(
        query,
        top_k=3
    )

    assert len(restored_results) == 3

    assert [
        result["metadata"]["chunk_id"]
        for result in results
    ] == [
        result["metadata"]["chunk_id"]
        for result in restored_results
    ]

print("\nINDEX PERSISTENCE TEST PASSED")

print("\nAll retriever tests passed!")
