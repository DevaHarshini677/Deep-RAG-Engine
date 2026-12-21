
from core.retriever import Retriever


print("Initializing Smart Retriever...")

retriever = Retriever(
    chunk_size=150,
    overlap=30,
    chunking_method="smart"
)


# Test document indexing

count = retriever.index_document(
    "data/documents/sample.txt"
)

assert count > 0

assert retriever.get_total_chunks() == count

print("\nSMART INDEXING TEST PASSED")

print("Total chunks:", count)


# Test semantic retrieval

results = retriever.retrieve(
    "What is Machine Learning?",
    top_k=3
)

assert results

assert "Machine Learning" in results[0]["text"]

print("\nSMART RETRIEVAL TEST PASSED")


# Test metadata and token limits

for result in results:

    assert (
        result["metadata"]["chunking_method"]
        == "sentence_aware"
    )

    assert retriever.smart_chunker.fits(
        result["text"]
    )

    print("\nRetrieved content:")
    print(result["text"])

    print(
        "Similarity:",
        round(result["score"], 4)
    )

    print(
        "Chunking method:",
        result["metadata"]["chunking_method"]
    )

    print(
        "Tokens:",
        retriever.smart_chunker.count_tokens(
            result["text"]
        )
    )


print("\nMETADATA AND TOKEN LIMIT TEST PASSED")

print("\nAll smart retriever tests passed!")
