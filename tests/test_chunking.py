
from core.document_loader import load_document
from core.text_cleaner import clean_documents
from core.chunking import chunk_text, chunk_documents


# Test overlapping chunks
text = "one two three four five six seven eight nine ten"

chunks = chunk_text(
    text,
    chunk_size=4,
    overlap=1
)

assert chunks == [
    "one two three four",
    "four five six seven",
    "seven eight nine ten"
]

print("OVERLAPPING CHUNKING TEST PASSED")

# Test empty text
assert chunk_text("") == []

print("EMPTY TEXT TEST PASSED")

# Test document processing pipeline
for extension in ["txt", "pdf", "docx"]:

    documents = load_document(
        f"data/documents/sample.{extension}"
    )

    cleaned = clean_documents(documents)

    chunks = chunk_documents(
        cleaned,
        chunk_size=10,
        overlap=2
    )

    assert chunks

    for chunk in chunks:

        assert chunk["metadata"]["word_count"] <= 10

        assert chunk["metadata"]["source"] == (
            f"sample.{extension}"
        )

        assert chunk["metadata"]["file_type"] == extension

        assert "chunk_id" in chunk["metadata"]

        if extension == "pdf":
            assert chunk["metadata"]["page"] == 1

    print(f"\n{extension.upper()} CHUNKING TEST PASSED")

    print(f"Total chunks: {len(chunks)}")

    for chunk in chunks:
        print(chunk)


print("\nAll chunking tests passed!")
