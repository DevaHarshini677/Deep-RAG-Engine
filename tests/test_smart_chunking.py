
from core.smart_chunking import SmartChunker
from core.document_loader import load_document
from core.text_cleaner import clean_documents
from core.embeddings import EmbeddingModel


print("Initializing Smart Chunker...")

chunker = SmartChunker(
    chunk_size=15,
    overlap=5
)


# Test 1: Sentence detection

text = (
    "Artificial Intelligence enables intelligent systems. "
    "Machine Learning learns from data. "
    "Deep Learning uses neural networks. "
    "RAG combines retrieval and generation."
)

sentences = chunker.split_sentences(text)

assert len(sentences) == 4

print("\nSENTENCE DETECTION TEST PASSED")


# Test 2: Sentence-aware chunking

chunks = chunker.chunk_text(text)

assert len(chunks) > 1

for chunk in chunks:

    assert len(chunk.split()) <= 15
    assert chunk.endswith(".")

for sentence in sentences:

    assert any(
        sentence in chunk
        for chunk in chunks
    )

print("\nSENTENCE-AWARE CHUNKING TEST PASSED")

for index, chunk in enumerate(chunks, start=1):

    print(f"\nChunk {index}:")
    print(chunk)
    print("Words:", len(chunk.split()))


# Test 3: Overlapping context

assert sentences[2] in chunks[0]
assert sentences[2] in chunks[1]

print("\nOVERLAP TEST PASSED")


# Test 4: Long sentence handling

long_text = " ".join(
    ["intelligence"] * 100
)

long_chunks = chunker.chunk_text(long_text)

assert len(long_chunks) > 1

assert all(
    len(chunk.split()) <= 15
    for chunk in long_chunks
)

assert " ".join(long_chunks) == long_text

print("\nLONG SENTENCE TEST PASSED")


# Test 5: Empty text

assert chunker.chunk_text("") == []
assert chunker.chunk_text("   ") == []

print("\nEMPTY TEXT TEST PASSED")


# Test 6: Document metadata

documents = load_document(
    "data/documents/sample.txt"
)

cleaned = clean_documents(documents)

document_chunks = chunker.chunk_documents(
    cleaned
)

assert document_chunks

for chunk in document_chunks:

    metadata = chunk["metadata"]

    assert metadata["source"] == "sample.txt"
    assert metadata["chunk_id"]
    assert metadata["chunk_number"] > 0

    assert (
        metadata["chunking_method"]
        == "sentence_aware"
    )

print("\nDOCUMENT METADATA TEST PASSED")


# Test 7: Actual embedding token limit

embedding_model = EmbeddingModel()

tokenizer = embedding_model.model.tokenizer

token_chunker = SmartChunker(
    chunk_size=150,
    overlap=30,
    tokenizer=tokenizer,
    max_tokens=256
)

token_text = " ".join(
    ["internationalization"] * 300
)

token_chunks = token_chunker.chunk_text(
    token_text
)

assert len(token_chunks) > 1

for chunk in token_chunks:

    assert token_chunker.count_tokens(chunk) <= 256

print("\nTOKEN LIMIT TEST PASSED")

print("\nAll smart chunking tests passed!")
