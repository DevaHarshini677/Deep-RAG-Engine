
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app

from backend.config import MAX_UPLOAD_SIZE_BYTES

from backend.services.rag_service import (
    RAGService,
    get_rag_service
)


print("Initializing Document API Tests...")


service = RAGService()

pipeline = service.initialize()

app.dependency_overrides[get_rag_service] = (
    lambda: service
)


try:

    with TestClient(app) as client:

        with patch.object(
            pipeline.llm,
            "generate"
        ) as mock_generate:

            content = (
                b"Machine Learning allows systems "
                b"to learn patterns from data."
            )

            # Test 1: Valid document upload

            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        "original.txt",
                        content,
                        "text/plain"
                    )
                }
            )

            assert response.status_code == 200

            result = response.json()

            assert result["status"] == "indexed"

            assert result["indexed_chunks"] == 1

            print("\nVALID UPLOAD TEST PASSED")

            print(result)


            # Test 2: Duplicate upload

            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        "duplicate.txt",
                        content,
                        "text/plain"
                    )
                }
            )

            assert response.status_code == 200

            result = response.json()

            assert result["status"] == "duplicate"

            assert result["indexed_chunks"] == 0

            assert result["duplicate_type"] == "file"

            print("\nDUPLICATE UPLOAD TEST PASSED")


            # Test 3: Unsupported extension

            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        "sample.exe",
                        b"invalid",
                        "application/octet-stream"
                    )
                }
            )

            assert response.status_code == 400

            print("\nUNSUPPORTED FORMAT TEST PASSED")


            # Test 4: Empty file

            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        "empty.txt",
                        b"",
                        "text/plain"
                    )
                }
            )

            assert response.status_code == 400

            print("\nEMPTY FILE PROTECTION PASSED")


            # Test 5: Whitespace-only document

            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        "blank.txt",
                        b"   \n   ",
                        "text/plain"
                    )
                }
            )

            assert response.status_code == 200

            assert response.json()["status"] == "empty"

            print("\nEMPTY CONTENT TEST PASSED")


            # Test 6: Oversized file

            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        "large.txt",
                        b"a" * (MAX_UPLOAD_SIZE_BYTES + 1),
                        "text/plain"
                    )
                }
            )

            assert response.status_code == 413

            print("\nFILE SIZE LIMIT TEST PASSED")


            # Test 7: Missing upload field

            response = client.post(
                "/documents/upload"
            )

            assert response.status_code == 422

            print("\nMISSING FILE TEST PASSED")


            # Test 8: Invalid filename

            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        "../unsafe.txt",
                        b"unsafe",
                        "text/plain"
                    )
                }
            )

            assert response.status_code == 400

            print("\nFILENAME SECURITY TEST PASSED")


            # Test 9: Index integrity

            assert service.get_total_chunks() == 1

            statistics = service.get_statistics()

            assert statistics["unique_documents"] == 1

            assert statistics["skipped_duplicates"] == 1

            print("\nINDEX INTEGRITY TEST PASSED")


            # Test 10: No Gemini generation calls

            mock_generate.assert_not_called()

            print("\nAPI CALL PROTECTION TEST PASSED")


finally:

    app.dependency_overrides.pop(
        get_rag_service,
        None
    )


print("\nAll document API tests passed!")
# ==================================================
# Document Statistics API Tests
# ==================================================

print("\nInitializing Statistics API Tests...")

statistics_service = RAGService()

statistics_pipeline = statistics_service.initialize()

app.dependency_overrides[get_rag_service] = (
    lambda: statistics_service
)

try:

    with TestClient(app) as client:

        with patch.object(
            statistics_pipeline.llm,
            "generate"
        ) as mock_generate:

            # Test 1: Empty index statistics

            response = client.get(
                "/documents/statistics"
            )

            assert response.status_code == 200

            result = response.json()

            assert result["unique_documents"] == 0
            assert result["registered_file_hashes"] == 0
            assert result["registered_content_hashes"] == 0
            assert result["total_registered_chunks"] == 0
            assert result["total_indexed_chunks"] == 0
            assert result["skipped_duplicates"] == 0
            assert result["untracked_chunks"] == 0
            assert result["duplicate_detection_enabled"] is True

            print("\nEMPTY INDEX STATISTICS TEST PASSED")


            # Test 2: Upload first document

            first_content = (
                b"Machine Learning enables computers "
                b"to learn patterns from data."
            )

            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        "machine_learning.txt",
                        first_content,
                        "text/plain"
                    )
                }
            )

            assert response.status_code == 200

            result = response.json()

            assert result["status"] == "indexed"

            first_chunks = result["indexed_chunks"]

            assert first_chunks > 0

            print("\nFIRST DOCUMENT UPLOAD TEST PASSED")


            # Test 3: Single document statistics

            response = client.get(
                "/documents/statistics"
            )

            assert response.status_code == 200

            result = response.json()

            assert result["unique_documents"] == 1
            assert result["registered_file_hashes"] == 1
            assert result["registered_content_hashes"] == 1
            assert result["total_registered_chunks"] == first_chunks
            assert result["total_indexed_chunks"] == first_chunks
            assert result["skipped_duplicates"] == 0
            assert result["untracked_chunks"] == 0

            print("\nSINGLE DOCUMENT STATISTICS TEST PASSED")


            # Test 4: Duplicate document upload

            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        "duplicate.txt",
                        first_content,
                        "text/plain"
                    )
                }
            )

            assert response.status_code == 200

            result = response.json()

            assert result["status"] == "duplicate"
            assert result["indexed_chunks"] == 0
            assert result["duplicate_type"] == "file"

            print("\nDUPLICATE DOCUMENT UPLOAD TEST PASSED")


            # Test 5: Duplicate statistics

            response = client.get(
                "/documents/statistics"
            )

            assert response.status_code == 200

            result = response.json()

            assert result["unique_documents"] == 1
            assert result["registered_file_hashes"] == 1
            assert result["registered_content_hashes"] == 1
            assert result["total_indexed_chunks"] == first_chunks
            assert result["skipped_duplicates"] == 1

            print("\nDUPLICATE STATISTICS TEST PASSED")


            # Test 6: Upload second unique document

            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        "cloud_computing.txt",
                        (
                            b"Cloud computing provides "
                            b"on-demand computing resources "
                            b"over the internet."
                        ),
                        "text/plain"
                    )
                }
            )

            assert response.status_code == 200

            result = response.json()

            assert result["status"] == "indexed"

            second_chunks = result["indexed_chunks"]

            assert second_chunks > 0

            print("\nSECOND DOCUMENT UPLOAD TEST PASSED")


            # Test 7: Multiple document statistics

            response = client.get(
                "/documents/statistics"
            )

            assert response.status_code == 200

            result = response.json()

            expected_chunks = first_chunks + second_chunks

            assert result["unique_documents"] == 2
            assert result["registered_file_hashes"] == 2
            assert result["registered_content_hashes"] == 2
            assert result["total_registered_chunks"] == expected_chunks
            assert result["total_indexed_chunks"] == expected_chunks
            assert result["skipped_duplicates"] == 1
            assert result["untracked_chunks"] == 0

            print("\nMULTIPLE DOCUMENT STATISTICS TEST PASSED")


            # Test 8: Index consistency

            assert (
                result["total_registered_chunks"]
                + result["untracked_chunks"]
                == result["total_indexed_chunks"]
            )

            assert (
                statistics_service.get_total_chunks()
                == result["total_indexed_chunks"]
            )

            print("\nINDEX CONSISTENCY TEST PASSED")

            print("\nFinal document statistics:")

            for key, value in result.items():

                print(f"{key}: {value}")


            # Test 9: Gemini API call protection

            mock_generate.assert_not_called()

            print("\nSTATISTICS API CALL PROTECTION TEST PASSED")


        # Test 10: Statistics error handling

        with patch.object(
            statistics_service,
            "get_statistics",
            side_effect=RuntimeError(
                "Simulated statistics failure"
            )
        ):

            response = client.get(
                "/documents/statistics"
            )

            assert response.status_code == 500

            assert response.json()["detail"] == (
                "Unable to retrieve document statistics"
            )

            print("\nSTATISTICS ERROR HANDLING TEST PASSED")


finally:

    app.dependency_overrides.pop(
        get_rag_service,
        None
    )


print("\nAll statistics API tests passed!")

print("\nAll document and statistics API tests completed!")
# ==================================================
# Document Listing API Tests
# ==================================================

import hashlib

print("\nInitializing Document Listing API Tests...")

listing_service = RAGService()

listing_pipeline = listing_service.initialize()

app.dependency_overrides[get_rag_service] = (
    lambda: listing_service
)

try:

    with TestClient(app) as client:

        with patch.object(
            listing_pipeline.llm,
            "generate"
        ) as mock_generate:

            # Test 1: Empty document listing

            response = client.get("/documents")

            assert response.status_code == 200

            result = response.json()

            assert result["total_documents"] == 0
            assert result["total_indexed_chunks"] == 0
            assert result["untracked_chunks"] == 0
            assert result["documents"] == []

            print("\nEMPTY DOCUMENT LISTING TEST PASSED")


            # Test 2: Upload first document

            first_content = (
                b"Machine Learning enables systems "
                b"to learn patterns from data."
            )

            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        "machine_learning.txt",
                        first_content,
                        "text/plain"
                    )
                }
            )

            assert response.status_code == 200

            result = response.json()

            assert result["status"] == "indexed"

            first_chunks = result["indexed_chunks"]

            assert first_chunks > 0

            print("\nFIRST DOCUMENT INDEXING TEST PASSED")


            # Test 3: Single document listing

            response = client.get("/documents")

            assert response.status_code == 200

            result = response.json()

            assert result["total_documents"] == 1
            assert result["total_indexed_chunks"] == first_chunks
            assert result["untracked_chunks"] == 0

            document = result["documents"][0]

            assert document["source"] == "machine_learning.txt"
            assert document["file_type"] == "txt"
            assert document["chunk_count"] == first_chunks

            print("\nSINGLE DOCUMENT LISTING TEST PASSED")


            # Test 4: Document identifier validation

            expected_id = hashlib.sha256(
                first_content
            ).hexdigest()

            assert document["document_id"] == expected_id

            print("\nDOCUMENT IDENTIFIER TEST PASSED")


            # Test 5: Duplicate listing protection

            previous_listing = result

            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        "duplicate.txt",
                        first_content,
                        "text/plain"
                    )
                }
            )

            assert response.status_code == 200
            assert response.json()["status"] == "duplicate"

            response = client.get("/documents")

            assert response.status_code == 200
            assert response.json() == previous_listing

            print("\nDUPLICATE LISTING PROTECTION TEST PASSED")


            # Test 6: Multiple unique documents

            second_content = (
                b"Cloud computing delivers computing "
                b"resources over the internet."
            )

            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        "cloud_computing.txt",
                        second_content,
                        "text/plain"
                    )
                }
            )

            assert response.status_code == 200

            result = response.json()

            assert result["status"] == "indexed"

            second_chunks = result["indexed_chunks"]

            response = client.get("/documents")

            assert response.status_code == 200

            result = response.json()

            assert result["total_documents"] == 2

            assert result["total_indexed_chunks"] == (
                first_chunks + second_chunks
            )

            filenames = [
                document["source"]
                for document in result["documents"]
            ]

            assert filenames == [
                "cloud_computing.txt",
                "machine_learning.txt"
            ]

            print("\nMULTIPLE DOCUMENT LISTING TEST PASSED")


            # Test 7: Same filename, different content

            third_content = (
                b"Deep learning uses multilayer "
                b"neural networks for feature learning."
            )

            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        "machine_learning.txt",
                        third_content,
                        "text/plain"
                    )
                }
            )

            assert response.status_code == 200

            result = response.json()

            assert result["status"] == "indexed"

            third_chunks = result["indexed_chunks"]

            response = client.get("/documents")

            assert response.status_code == 200

            result = response.json()

            assert result["total_documents"] == 3

            matching_documents = [
                document
                for document in result["documents"]
                if document["source"] == "machine_learning.txt"
            ]

            assert len(matching_documents) == 2

            assert (
                matching_documents[0]["document_id"]
                != matching_documents[1]["document_id"]
            )

            print("\nSAME FILENAME DIFFERENT CONTENT TEST PASSED")


            # Test 8: Listing and statistics consistency

            response = client.get("/documents/statistics")

            assert response.status_code == 200

            statistics = response.json()

            expected_chunks = (
                first_chunks
                + second_chunks
                + third_chunks
            )

            assert result["total_documents"] == (
                statistics["unique_documents"]
            )

            assert result["total_indexed_chunks"] == (
                statistics["total_indexed_chunks"]
            )

            assert result["total_indexed_chunks"] == expected_chunks

            assert result["untracked_chunks"] == (
                statistics["untracked_chunks"]
            )

            assert (
                sum(
                    document["chunk_count"]
                    for document in result["documents"]
                )
                + result["untracked_chunks"]
                == result["total_indexed_chunks"]
            )

            print("\nLISTING STATISTICS CONSISTENCY TEST PASSED")

            print("\nFinal document listing:")

            for document in result["documents"]:

                print(document)


            # Test 9: Gemini API call protection

            mock_generate.assert_not_called()

            print("\nLISTING API CALL PROTECTION TEST PASSED")


        # Test 10: Listing error handling

        with patch.object(
            listing_service,
            "get_documents",
            side_effect=RuntimeError(
                "Simulated document listing failure"
            )
        ):

            response = client.get("/documents")

            assert response.status_code == 500

            assert response.json()["detail"] == (
                "Unable to retrieve document list"
            )

            print("\nLISTING ERROR HANDLING TEST PASSED")


finally:

    app.dependency_overrides.pop(
        get_rag_service,
        None
    )


print("\nAll document listing API tests passed!")

print("\nAll 30 document management API tests completed!")