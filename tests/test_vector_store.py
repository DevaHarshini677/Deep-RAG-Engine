
import numpy as np
from tempfile import TemporaryDirectory

from core.document_loader import load_document
from core.text_cleaner import clean_documents
from core.chunking import chunk_documents
from core.embeddings import EmbeddingModel
from core.vector_store import VectorStore


print("Loading embedding model...")

model = EmbeddingModel()

documents = load_document(
    "data/documents/sample.txt"
)

cleaned = clean_documents(documents)

chunks = chunk_documents(
    cleaned,
    chunk_size=10,
    overlap=2
)

embeddings = model.embed_documents(chunks)

store = VectorStore(
    dimension=model.get_dimension()
)

store.add_embeddings(embeddings, chunks)

assert store.get_total_vectors() == len(chunks)

print("\nVECTOR INDEXING TEST PASSED")
print("Total stored vectors:", store.get_total_vectors())


# Test similarity search

query = "What is machine learning?"

query_embedding = model.embed_query(query)

results = store.search(
    query_embedding,
    top_k=3
)

assert len(results) == 3

assert results[0]["score"] >= results[1]["score"]
assert results[1]["score"] >= results[2]["score"]

assert "machine learning" in results[0]["text"].lower()

print("\nSIMILARITY SEARCH TEST PASSED")

print("Query:", query)

for rank, result in enumerate(results, start=1):

    print(f"\nRank: {rank}")
    print("Text:", result["text"])
    print("Score:", round(result["score"], 4))
    print("Source:", result["metadata"]["source"])


# Test saving and loading

with TemporaryDirectory() as directory:

    store.save(directory)

    new_store = VectorStore(
        dimension=model.get_dimension()
    )

    new_store.load(directory)

    assert new_store.get_total_vectors() == len(chunks)

    loaded_results = new_store.search(
        query_embedding,
        top_k=3
    )

    assert [
        result["metadata"]["chunk_id"]
        for result in results
    ] == [
        result["metadata"]["chunk_id"]
        for result in loaded_results
    ]

    assert np.allclose(
        [result["score"] for result in results],
        [result["score"] for result in loaded_results]
    )

print("\nINDEX SAVE AND LOAD TEST PASSED")


# Test empty vector store

empty_store = VectorStore()

assert empty_store.search(query_embedding) == []

print("\nEMPTY INDEX TEST PASSED")

print("\nAll vector store tests passed!")
