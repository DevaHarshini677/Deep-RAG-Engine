
from uuid import uuid4


def chunk_text(text, chunk_size=150, overlap=30):

    # Validate parameters
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be between 0 and chunk size"
        )

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):

        end = min(start + chunk_size, len(words))

        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        # Stop when the document ends
        if end == len(words):
            break

        # Move forward while preserving overlap
        start = end - overlap

    return chunks


def chunk_documents(documents, chunk_size=150, overlap=30):

    all_chunks = []

    for document in documents:

        text_chunks = chunk_text(
            document["text"],
            chunk_size,
            overlap
        )

        for index, text in enumerate(text_chunks, start=1):

            metadata = document["metadata"].copy()

            metadata.update({
                "chunk_id": str(uuid4()),
                "chunk_number": index,
                "word_count": len(text.split())
            })

            all_chunks.append({
                "text": text,
                "metadata": metadata
            })

    return all_chunks
