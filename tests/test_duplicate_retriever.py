
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pymupdf

from docx import Document

from core.retriever import Retriever


print("Initializing Duplicate Retriever Tests...")


retriever = Retriever(
    retrieval_mode="hybrid",
    enable_duplicate_detection=True
)


# Test 1: Configuration

assert retriever.enable_duplicate_detection

assert retriever.get_total_chunks() == 0

assert retriever.get_duplicate_statistics()[
    "unique_documents"
] == 0

print("\nCONFIGURATION TEST PASSED")


with TemporaryDirectory() as temp_dir:

    directory = Path(temp_dir)

    original = directory / "original.txt"

    renamed = directory / "renamed.txt"

    formatted = directory / "formatted.txt"

    docx_file = directory / "original.docx"

    pdf_file = directory / "original.pdf"

    different = directory / "faiss.txt"

    empty_file = directory / "empty.txt"

    index_directory = directory / "saved_index"


    text = (
        "Machine Learning allows systems "
        "to learn patterns from data."
    )


    original.write_text(
        text,
        encoding="utf-8"
    )

    renamed.write_bytes(
        original.read_bytes()
    )

    formatted.write_text(
        "Machine Learning allows systems\n"
        "to learn patterns   from data.",
        encoding="utf-8"
    )

    different.write_text(
        "FAISS performs efficient "
        "vector similarity search.",
        encoding="utf-8"
    )

    empty_file.write_text(
        "   ",
        encoding="utf-8"
    )


    document = Document()

    document.add_paragraph(text)

    document.save(docx_file)


    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            text
        )

        pdf.save(pdf_file)


    # Test 2: Original document indexing

    count = retriever.index_document(
        original
    )

    assert count == 1

    assert retriever.get_total_chunks() == 1

    assert retriever.get_last_indexing_result()[
        "status"
    ] == "indexed"

    print("\nORIGINAL DOCUMENT INDEXING PASSED")


    # Test 3: Persistent fingerprint metadata

    metadata = (
        retriever.vector_store.chunks[0]["metadata"]
    )

    assert len(
        metadata["document_file_hash"]
    ) == 64

    assert len(
        metadata["document_content_hash"]
    ) == 64

    print("\nDOCUMENT FINGERPRINT METADATA PASSED")


    # Test 4: Same file duplicate

    assert retriever.index_document(
        original
    ) == 0

    assert retriever.get_last_indexing_result()[
        "duplicate_type"
    ] == "file"

    print("\nSAME FILE DUPLICATE TEST PASSED")


    # Test 5: Renamed file duplicate

    with patch.object(
        retriever.embedding_model,
        "embed_documents"
    ) as mock_embed:

        assert retriever.index_document(
            renamed
        ) == 0

        mock_embed.assert_not_called()

    result = retriever.get_last_indexing_result()

    assert result["duplicate_type"] == "file"

    assert result["original_document"][
        "source"
    ] == "original.txt"

    print("\nRENAMED FILE DUPLICATE TEST PASSED")


    # Test 6: Content duplicate

    with patch.object(
        retriever.embedding_model,
        "embed_documents"
    ) as mock_embed:

        assert retriever.index_document(
            formatted
        ) == 0

        mock_embed.assert_not_called()

    assert retriever.get_last_indexing_result()[
        "duplicate_type"
    ] == "content"

    print("\nCONTENT DUPLICATE TEST PASSED")


    # Test 7: DOCX duplicate

    assert retriever.index_document(
        docx_file
    ) == 0

    assert retriever.get_last_indexing_result()[
        "duplicate_type"
    ] == "content"

    print("\nDOCX DUPLICATE TEST PASSED")


    # Test 8: PDF duplicate

    assert retriever.index_document(
        pdf_file
    ) == 0

    assert retriever.get_last_indexing_result()[
        "duplicate_type"
    ] == "content"

    print("\nPDF DUPLICATE TEST PASSED")


    # Test 9: Empty document protection

    assert retriever.index_document(
        empty_file
    ) == 0

    assert retriever.get_last_indexing_result()[
        "status"
    ] == "empty"

    print("\nEMPTY DOCUMENT PROTECTION PASSED")


    # Test 10: Different document indexing

    assert retriever.index_document(
        different
    ) == 1

    assert retriever.get_total_chunks() == 2

    print("\nUNIQUE DOCUMENT INDEXING PASSED")


    # Test 11: Duplicate statistics

    statistics = (
        retriever.get_duplicate_statistics()
    )

    assert statistics["unique_documents"] == 2

    assert statistics["skipped_duplicates"] == 5

    assert statistics["total_indexed_chunks"] == 2

    assert statistics["untracked_chunks"] == 0

    print("\nDUPLICATE STATISTICS TEST PASSED")

    print("\nUnique documents:", 2)

    print("Skipped duplicates:", 5)

    print("Total indexed chunks:", 2)


    # Test 12: Retrieval compatibility

    results = retriever.retrieve(
        "What is Machine Learning?",
        top_k=2
    )

    assert results

    assert results[0]["metadata"][
        "source"
    ] == "original.txt"

    assert len(results) == 2

    print("\nHYBRID RETRIEVAL COMPATIBILITY PASSED")


    # Test 13: Save index

    retriever.save_index(
        index_directory
    )

    assert (
        index_directory / "index.faiss"
    ).is_file()

    assert (
        index_directory / "chunks.json"
    ).is_file()

    print("\nINDEX PERSISTENCE TEST PASSED")


    # Test 14: Load index and rebuild registry

    restored = Retriever(
        retrieval_mode="hybrid",
        enable_duplicate_detection=True
    )

    restored.load_index(
        index_directory
    )

    assert restored.get_total_chunks() == 2

    restored_statistics = (
        restored.get_duplicate_statistics()
    )

    assert restored_statistics[
        "unique_documents"
    ] == 2

    assert restored_statistics[
        "total_registered_chunks"
    ] == 2

    assert restored_statistics[
        "skipped_duplicates"
    ] == 0

    print("\nPERSISTENT REGISTRY RESTORATION PASSED")


    # Test 15: Duplicate detection after reload

    with patch.object(
        restored.embedding_model,
        "embed_documents"
    ) as mock_embed:

        assert restored.index_document(
            renamed
        ) == 0

        assert restored.index_document(
            docx_file
        ) == 0

        mock_embed.assert_not_called()

    assert restored.get_total_chunks() == 2

    print("\nPOST RELOAD DUPLICATE DETECTION PASSED")


    # Test 16: Retrieval after reload

    restored_results = restored.retrieve(
        "What is Machine Learning?",
        top_k=2
    )

    assert [
        result["metadata"]["chunk_id"]
        for result in results
    ] == [
        result["metadata"]["chunk_id"]
        for result in restored_results
    ]

    print("\nPOST RELOAD RETRIEVAL PASSED")


    # Test 17: Disabled duplicate detection

    restored.enable_duplicate_detection = False

    assert restored.index_document(
        original
    ) == 1

    assert restored.get_total_chunks() == 3

    print("\nDISABLED DUPLICATE DETECTION PASSED")


    # Test 18: Re-enable duplicate detection

    restored.enable_duplicate_detection = True

    assert restored.index_document(
        original
    ) == 0

    assert restored.get_total_chunks() == 3

    print("\nRE-ENABLED DUPLICATE DETECTION PASSED")


    # Test 19: Directory indexing

    batch_directory = directory / "batch"

    batch_directory.mkdir()

    (batch_directory / "a_original.txt").write_text(
        "Python is a programming language.",
        encoding="utf-8"
    )

    (batch_directory / "b_duplicate.txt").write_text(
        "Python is a programming language.",
        encoding="utf-8"
    )

    previous_count = restored.get_total_chunks()

    batch_count = restored.index_directory(
        batch_directory
    )

    assert batch_count == 1

    assert restored.get_total_chunks() == (
        previous_count + 1
    )

    print("\nDIRECTORY DUPLICATE DETECTION PASSED")


print("\nAll duplicate retriever tests passed!")
