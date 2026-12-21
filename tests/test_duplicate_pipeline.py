
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from core.rag_pipeline import RAGPipeline


print("Initializing Duplicate Pipeline Tests...")


rag = RAGPipeline(
    enable_query_rewriting=False
)


# Test 1: Default configuration

assert rag.retriever.enable_duplicate_detection

assert rag.get_total_chunks() == 0

print("\nDEFAULT CONFIGURATION TEST PASSED")


with TemporaryDirectory() as temp_dir:

    directory = Path(temp_dir)

    original = directory / "original.txt"

    duplicate = directory / "duplicate.txt"

    different = directory / "faiss.txt"

    saved_index = directory / "saved_index"


    original.write_text(
        "Machine Learning allows systems "
        "to learn patterns from data.",
        encoding="utf-8"
    )

    duplicate.write_bytes(
        original.read_bytes()
    )

    different.write_text(
        "FAISS performs efficient "
        "vector similarity search.",
        encoding="utf-8"
    )


    with patch.object(
        rag.llm,
        "generate"
    ) as mock_generate:

        # Test 2: Original document indexing

        assert rag.index_document(original) == 1

        assert rag.get_last_indexing_result()[
            "status"
        ] == "indexed"

        print("\nORIGINAL INDEXING TEST PASSED")


        # Test 3: Duplicate protection

        assert rag.index_document(duplicate) == 0

        result = rag.get_last_indexing_result()

        assert result["status"] == "duplicate"

        assert result["duplicate_type"] == "file"

        assert result["original_document"][
            "source"
        ] == "original.txt"

        print("\nDUPLICATE PROTECTION TEST PASSED")


        # Test 4: Unique document indexing

        assert rag.index_document(different) == 1

        assert rag.get_total_chunks() == 2

        print("\nUNIQUE DOCUMENT TEST PASSED")


        # Test 5: Pipeline statistics

        statistics = rag.get_duplicate_statistics()

        assert statistics["unique_documents"] == 2

        assert statistics["skipped_duplicates"] == 1

        assert statistics["total_indexed_chunks"] == 2

        print("\nPIPELINE STATISTICS TEST PASSED")

        print("\nDuplicate statistics:")

        for key, value in statistics.items():

            print(f"{key}: {value}")


        # Test 6: Save index

        rag.save_index(saved_index)

        assert (saved_index / "index.faiss").is_file()

        assert (saved_index / "chunks.json").is_file()

        print("\nINDEX SAVE TEST PASSED")


        # Test 7: Reload index

        rag.load_index(saved_index)

        assert rag.get_total_chunks() == 2

        assert rag.get_duplicate_statistics()[
            "unique_documents"
        ] == 2

        print("\nINDEX RELOAD TEST PASSED")


        # Test 8: Persistent duplicate protection

        assert rag.index_document(duplicate) == 0

        assert rag.get_total_chunks() == 2

        print("\nPERSISTENT DUPLICATE PROTECTION PASSED")


        # Test 9: No Gemini API usage

        mock_generate.assert_not_called()

        print("\nAPI CALL PROTECTION TEST PASSED")


print("\nAll duplicate pipeline tests passed!")
