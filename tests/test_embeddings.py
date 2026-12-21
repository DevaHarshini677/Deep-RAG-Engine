
import numpy as np

from core.document_loader import load_document
from core.text_cleaner import clean_documents
from core.chunking import chunk_documents
from core.embeddings import EmbeddingModel


print("Loading embedding model...")

model = EmbeddingModel()

print("Model loaded successfully")

print("Embedding dimension:", model.get_dimension())

assert model.get_dimension() == 384


# Test semantic similarity
texts = [
    "Machine learning learns patterns from data.",
    "Computers learn from examples using machine learning.",
    "Cricket is a popular outdoor sport."
]

embeddings = model.embed_texts(texts)

assert embeddings.shape == (3, 384)
assert embeddings.dtype == np.float32

assert np.allclose(
    np.linalg.norm(embeddings, axis=1),
    1.0,
    atol=1e-5
)

print("\nTEXT EMBEDDING TEST PASSED")

print("Embedding shape:", embeddings.shape)

similar_score = float(
    np.dot(embeddings[0], embeddings[1])
)

different_score = float(
    np.dot(embeddings[0], embeddings[2])
)

print("Related text similarity:", similar_score)
print("Unrelated text similarity:", different_score)

assert similar_score > different_score

print("SEMANTIC SIMILARITY TEST PASSED")


# Test document processing pipeline
documents = load_document(
    "data/documents/sample.txt"
)

cleaned = clean_documents(documents)

chunks = chunk_documents(
    cleaned,
    chunk_size=10,
    overlap=2
)

document_embeddings = model.embed_documents(chunks)

assert document_embeddings.shape == (
    len(chunks), 384
)

print("\nDOCUMENT EMBEDDING TEST PASSED")

print("Total chunks:", len(chunks))
print("Embedding shape:", document_embeddings.shape)


# Test query embedding
query = "What is machine learning?"

query_embedding = model.embed_query(query)

assert query_embedding.shape == (384,)

print("\nQUERY EMBEDDING TEST PASSED")

print("Query embedding shape:", query_embedding.shape)

print("\nAll embedding tests passed!")
