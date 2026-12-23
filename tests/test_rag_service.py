
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from backend.services.rag_service import (
    RAGService,
    get_rag_service
)

from backend.schemas import (
    QueryResponse,
    StatisticsResponse,
    IndexResponse
)


print("Initializing RAG Service Tests...")


# Test 1: Lazy initialization

service = RAGService()

assert not service.is_initialized()

print("\nLAZY INITIALIZATION TEST PASSED")


# Test 2: Shared service instance

assert get_rag_service() is get_rag_service()

print("\nSHARED SERVICE INSTANCE TEST PASSED")


# Test 3: Pipeline initialization

pipeline = service.initialize()

assert service.is_initialized()

assert pipeline is not None

print("\nPIPELINE INITIALIZATION TEST PASSED")


# Test 4: Pipeline reuse

assert service.initialize() is pipeline

print("\nPIPELINE REUSE TEST PASSED")


with patch.object(
    pipeline.llm,
    "generate"
) as mock_generate:

    # Test 5: Empty index

    assert service.get_total_chunks() == 0

    print("\nEMPTY INDEX TEST PASSED")


    # Test 6: Empty index question answering

    result = service.ask(
        "What is Machine Learning?"
    )

    response = QueryResponse.model_validate(
        result
    )

    assert response.answer_status == (
        "insufficient_context"
    )

    assert len(response.sources) == 0

    print("\nEMPTY INDEX QUERY TEST PASSED")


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


        # Test 7: Document indexing

        result = service.index_document(
            original
        )

        assert result["status"] == "indexed"

        assert result["indexed_chunks"] == 1

        print("\nDOCUMENT INDEXING TEST PASSED")


        # Test 8: Duplicate detection

        result = service.index_document(
            duplicate
        )

        assert result["status"] == "duplicate"

        assert result["indexed_chunks"] == 0

        assert result["duplicate_type"] == "file"

        print("\nDUPLICATE DETECTION TEST PASSED")


        # Test 9: Multiple unique documents

        result = service.index_document(
            different
        )

        assert result["status"] == "indexed"

        assert service.get_total_chunks() == 2

        print("\nMULTI-DOCUMENT INDEXING TEST PASSED")


        # Test 10: Statistics response validation

        statistics = StatisticsResponse.model_validate(
            service.get_statistics()
        )

        assert statistics.unique_documents == 2

        assert statistics.skipped_duplicates == 1

        assert statistics.total_indexed_chunks == 2

        print("\nSTATISTICS VALIDATION TEST PASSED")


        print("\nService statistics:")

        for key, value in statistics.model_dump().items():

            print(f"{key}: {value}")


        # Test 11: Save index

        result = IndexResponse.model_validate(
            service.save_index(saved_index)
        )

        assert result.status == "success"

        assert result.total_indexed_chunks == 2

        assert (saved_index / "index.faiss").is_file()

        assert (saved_index / "chunks.json").is_file()

        print("\nINDEX SAVE TEST PASSED")


        # Test 12: Load index

        result = IndexResponse.model_validate(
            service.load_index(saved_index)
        )

        assert result.status == "success"

        assert service.get_total_chunks() == 2

        print("\nINDEX LOAD TEST PASSED")


        # Test 13: Persistent duplicate protection

        result = service.index_document(
            duplicate
        )

        assert result["status"] == "duplicate"

        assert service.get_total_chunks() == 2

        print("\nPERSISTENT DUPLICATE TEST PASSED")


    # Test 14: No unnecessary Gemini API calls

    mock_generate.assert_not_called()

    print("\nAPI CALL PROTECTION TEST PASSED")


print("\nAll RAG service tests passed!")
# ==========================================
# INDEX PERSISTENCE API TESTS
# ==========================================

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app

from backend.services.rag_service import (
    RAGService,
    get_rag_service
)


print("\n" + "=" * 60)
print("INDEX PERSISTENCE API TESTS")
print("=" * 60)


with TemporaryDirectory() as temp_dir:

    test_index_dir = (
        Path(temp_dir) / "vector_index"
    )

    persistence_service = RAGService()

    persistence_pipeline = (
        persistence_service.initialize()
    )

    app.dependency_overrides[
        get_rag_service
    ] = lambda: persistence_service

    try:

        with (
            TestClient(app) as client,

            patch(
                "backend.routes.index.VECTOR_INDEX_DIR",
                test_index_dir
            ),

            patch.object(
                persistence_service,
                "save_index",
                side_effect=lambda: RAGService.save_index(
                    persistence_service,
                    test_index_dir
                )
            ),

            patch.object(
                persistence_service,
                "load_index",
                side_effect=lambda: RAGService.load_index(
                    persistence_service,
                    test_index_dir
                )
            ),

            patch.object(
                persistence_pipeline.llm,
                "generate"
            ) as mock_generate
        ):

            # TEST 1: Empty index save

            response = client.post("/index/save")

            assert response.status_code == 400

            assert response.json()["detail"] == (
                "Cannot save an empty index"
            )

            print("TEST 1 PASSED: Empty index save")


            # TEST 2: Missing saved index

            response = client.post("/index/load")

            assert response.status_code == 404

            assert response.json()["detail"] == (
                "Saved vector index not found"
            )

            print("TEST 2 PASSED: Missing saved index")


            # TEST 3: Upload document

            document_content = (
                b"Retrieval Augmented Generation combines "
                b"information retrieval with language "
                b"model generation."
            )

            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        "rag_sample.txt",
                        document_content,
                        "text/plain"
                    )
                }
            )

            assert response.status_code == 200

            assert response.json()["status"] == "indexed"

            original_chunks = response.json()[
                "indexed_chunks"
            ]

            assert original_chunks > 0

            original_listing = client.get(
                "/documents"
            ).json()

            print("TEST 3 PASSED: Document upload")


            # TEST 4: Save index

            response = client.post("/index/save")

            assert response.status_code == 200

            assert response.json()["status"] == "success"

            assert response.json()[
                "total_indexed_chunks"
            ] == original_chunks

            print("TEST 4 PASSED: Index save")


            # TEST 5: Verify persistent files

            assert (
                test_index_dir / "index.faiss"
            ).is_file()

            assert (
                test_index_dir / "chunks.json"
            ).is_file()

            print("TEST 5 PASSED: Persistent files")


            # TEST 6: Modify active index

            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        "additional.txt",
                        b"Cloud computing provides scalable resources.",
                        "text/plain"
                    )
                }
            )

            assert response.status_code == 200

            assert response.json()["status"] == "indexed"

            assert (
                persistence_service.get_total_chunks()
                > original_chunks
            )

            print("TEST 6 PASSED: Active index modification")


            # TEST 7: Restore saved index

            response = client.post("/index/load")

            assert response.status_code == 200

            assert response.json()["status"] == "success"

            assert response.json()[
                "total_indexed_chunks"
            ] == original_chunks

            print("TEST 7 PASSED: Index restoration")


            # TEST 8: Restore document metadata

            response = client.get("/documents")

            assert response.status_code == 200

            assert response.json() == original_listing

            print("TEST 8 PASSED: Metadata restoration")


            # TEST 9: Persistent duplicate detection

            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        "duplicate.txt",
                        document_content,
                        "text/plain"
                    )
                }
            )

            assert response.status_code == 200

            assert response.json()["status"] == "duplicate"

            assert response.json()["duplicate_type"] == "file"

            assert response.json()["indexed_chunks"] == 0

            print("TEST 9 PASSED: Persistent duplicate detection")


            # TEST 10: Restored retrieval

            results = (
                persistence_pipeline.retriever.retrieve(
                    "What is Retrieval Augmented Generation?",
                    top_k=1
                )
            )

            assert len(results) == 1

            assert results[0]["metadata"]["source"] == (
                "rag_sample.txt"
            )

            print("TEST 10 PASSED: Restored retrieval")


            # TEST 11: No Gemini API usage

            mock_generate.assert_not_called()

            print("TEST 11 PASSED: No Gemini API usage")


        with TestClient(app) as client:

            # TEST 12: Save exception handling

            with patch.object(
                persistence_service,
                "save_index",
                side_effect=RuntimeError(
                    "Simulated save failure"
                )
            ):

                response = client.post("/index/save")

                assert response.status_code == 500

                assert response.json()["detail"] == (
                    "Unable to save vector index"
                )

            print("TEST 12 PASSED: Save exception handling")


            # TEST 13: Load exception handling

            with (
                patch(
                    "backend.routes.index.VECTOR_INDEX_DIR",
                    test_index_dir
                ),

                patch.object(
                    persistence_service,
                    "load_index",
                    side_effect=RuntimeError(
                        "Simulated load failure"
                    )
                )
            ):

                response = client.post("/index/load")

                assert response.status_code == 500

                assert response.json()["detail"] == (
                    "Unable to load vector index"
                )

            print("TEST 13 PASSED: Load exception handling")


    finally:

        app.dependency_overrides.pop(
            get_rag_service,
            None
        )


print("\n" + "=" * 60)
print("All 13 index persistence API tests passed!")
print("=" * 60)