
import json

from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app

from backend.services.rag_service import (
    RAGService,
    get_rag_service
)


print("Initializing Query API Tests...")


service = RAGService()

pipeline = service.initialize()


app.dependency_overrides[get_rag_service] = (
    lambda: service
)


try:

    with TestClient(app) as client:

        # Test 1: Empty index protection

        with patch.object(
            pipeline.llm,
            "generate"
        ) as mock_generate:

            response = client.post(
                "/query",
                json={
                    "question": "What is Machine Learning?"
                }
            )

            assert response.status_code == 200

            result = response.json()

            assert result["answer_status"] == (
                "insufficient_context"
            )

            assert result["sources"] == []

            mock_generate.assert_not_called()

        print("\nEMPTY INDEX QUERY TEST PASSED")


        # Test 2: Upload document

        response = client.post(
            "/documents/upload",
            files={
                "file": (
                    "machine_learning.txt",
                    (
                        b"Machine Learning allows systems "
                        b"to learn patterns from data."
                    ),
                    "text/plain"
                )
            }
        )

        assert response.status_code == 200

        assert response.json()["status"] == "indexed"

        print("\nDOCUMENT UPLOAD TEST PASSED")


        # Mock Gemini responses

        grounding_response = json.dumps({
            "claims": [
                {
                    "claim": (
                        "Machine Learning allows systems "
                        "to learn patterns from data."
                    ),
                    "source_ids": [1],
                    "label": "supported",
                    "reason": (
                        "The cited document directly "
                        "supports the claim."
                    )
                }
            ]
        })


        with patch.object(
            pipeline.llm,
            "generate",
            side_effect=[
                "What is Machine Learning?",
                (
                    "Machine Learning allows systems "
                    "to learn patterns from data [Source 1]."
                ),
                grounding_response
            ]
        ) as mock_generate:

            # Test 3: Valid question

            response = client.post(
                "/query",
                json={
                    "question": "What is Machine Learning?",
                    "top_k": 3
                }
            )

            assert response.status_code == 200

            result = response.json()

            assert "Machine Learning" in result["answer"]

            print("\nVALID QUERY TEST PASSED")


            # Test 4: Source citations

            assert len(result["sources"]) == 1

            assert result["sources"][0]["source"] == (
                "machine_learning.txt"
            )

            assert "[Source 1]" in result["answer"]

            print("\nSOURCE CITATION TEST PASSED")


            # Test 5: Grounding validation

            assert result["answer_status"] == (
                "grounding_validated"
            )

            assert result["grounding_score"] == 1.0

            print("\nGROUNDING VALIDATION TEST PASSED")


            # Test 6: Hybrid retrieval

            assert result["sources"][0][
                "retrieval_mode"
            ] == "hybrid"

            print("\nHYBRID RETRIEVAL TEST PASSED")


            # Test 7: Reranking

            assert result["sources"][0][
                "reranking_enabled"
            ] is True

            assert result["sources"][0][
                "rerank_score"
            ] is not None

            print("\nRERANKING TEST PASSED")


            # Test 8: Gemini workflow

            assert mock_generate.call_count == 3

            print("\nLLM WORKFLOW TEST PASSED")


            print("\nGenerated answer:")

            print(result["answer"])

            print("\nAnswer status:")

            print(result["answer_status"])

            print("\nGrounding score:")

            print(result["grounding_score"])


        # Test 9: Empty question

        response = client.post(
            "/query",
            json={"question": ""}
        )

        assert response.status_code == 422

        print("\nEMPTY QUESTION PROTECTION PASSED")


        # Test 10: Whitespace-only question

        response = client.post(
            "/query",
            json={"question": "   "}
        )

        assert response.status_code == 422

        print("\nWHITESPACE QUESTION PROTECTION PASSED")


        # Test 11: Invalid top_k

        for value in [0, -1, 11]:

            response = client.post(
                "/query",
                json={
                    "question": "What is RAG?",
                    "top_k": value
                }
            )

            assert response.status_code == 422

        print("\nTOP K VALIDATION TEST PASSED")


        # Test 12: Missing question

        response = client.post(
            "/query",
            json={"top_k": 3}
        )

        assert response.status_code == 422

        print("\nMISSING QUESTION TEST PASSED")


        # Test 13: Unknown fields

        response = client.post(
            "/query",
            json={
                "question": "What is RAG?",
                "unknown_field": True
            }
        )

        assert response.status_code == 422

        print("\nUNKNOWN FIELD PROTECTION PASSED")


        # Test 14: Question length validation

        response = client.post(
            "/query",
            json={"question": "a" * 2001}
        )

        assert response.status_code == 422

        print("\nQUESTION LENGTH VALIDATION PASSED")


        # Test 15: Insufficient context
        # Simulate empty retrieval results independently
        # of relevance filtering and reranking thresholds.

        with patch.object(
            pipeline.llm,
            "generate",
            return_value="Who won the FIFA World Cup in 1998?"
        ) as mock_generate, patch.object(
            pipeline.retriever,
            "retrieve",
            return_value=[]
        ) as mock_retrieve:

            response = client.post(
                "/query",
                json={
                    "question": (
                        "Who won the FIFA World Cup in 1998?"
                    )
                }
            )

            assert response.status_code == 200

            result = response.json()

            assert result["answer_status"] == (
                "insufficient_context"
            )

            assert result["sources"] == []

            assert result["retrieved_chunks"] == 0

            assert result["candidate_chunks"] == 0

            assert result["accepted_chunks"] == 0

            assert result["rejected_chunks"] == 0

            assert result["acceptance_rate"] == 0.0

            assert result["grounding_validation_applied"] is False

            assert result["grounding_score"] is None

            assert result["answer"] == (
                "The provided documents do not contain "
                "sufficient information to answer this question."
            )

            expected_calls = (
                1 if pipeline.enable_query_rewriting else 0
            )

            assert mock_generate.call_count == expected_calls

            mock_retrieve.assert_called_once()

        print("\nINSUFFICIENT CONTEXT TEST PASSED")


        # Test 16: Unexpected service error

        with patch.object(
            service,
            "ask",
            side_effect=RuntimeError("Simulated failure")
        ):

            response = client.post(
                "/query",
                json={"question": "What is RAG?"}
            )

            assert response.status_code == 500

            assert response.json()["detail"] == (
                "Question answering failed. Please try again."
            )

        print("\nERROR HANDLING TEST PASSED")


finally:

    app.dependency_overrides.pop(
        get_rag_service,
        None
    )


print("\nAll query API tests passed!")
# ==========================================
# GEMINI FAILURE INTEGRATION TESTS
# ==========================================

from unittest.mock import patch, call

from google.genai import errors

from fastapi.testclient import TestClient

from backend.main import app

from backend.services.rag_service import (
    RAGService,
    get_rag_service
)


print("\n" + "=" * 60)
print("GEMINI FAILURE INTEGRATION TESTS")
print("=" * 60)


failure_service = RAGService()

failure_pipeline = failure_service.initialize()


app.dependency_overrides[
    get_rag_service
] = lambda: failure_service


def simulated_gemini_error(status_code):

    error_class = (
        errors.ServerError
        if status_code >= 500
        else errors.ClientError
    )

    return error_class(
        status_code,
        {
            "error": {
                "code": status_code,
                "message": "Simulated upstream failure"
            }
        }
    )


try:

    with TestClient(app) as client:

        # Prepare document context

        response = client.post(
            "/documents/upload",
            files={
                "file": (
                    "gemini_failure_sample.txt",
                    b"Machine Learning enables systems "
                    b"to learn patterns from data.",
                    "text/plain"
                )
            }
        )

        assert response.status_code == 200

        assert response.json()["status"] == "indexed"


        # TEST 1: Exhausted Gemini retries

        with (
            patch.object(
                failure_pipeline.query_rewriter,
                "rewrite",
                return_value="What is Machine Learning?"
            ),

            patch.object(
                failure_pipeline.llm.client.models,
                "generate_content",
                side_effect=simulated_gemini_error(503)
            ) as mock_generate,

            patch(
                "core.llm.time.sleep"
            ) as mock_sleep
        ):

            response = client.post(
                "/query",
                json={
                    "question": "What is Machine Learning?",
                    "top_k": 1
                }
            )

            assert response.status_code == 500

            assert response.json()["detail"] == (
                "Question answering failed. Please try again."
            )

            assert mock_generate.call_count == 3

            assert mock_sleep.call_args_list == [
                call(1.0),
                call(2.0)
            ]

        print("TEST 1 PASSED: Exhausted Gemini retries")


        # TEST 2: Permanent Gemini error

        with (
            patch.object(
                failure_pipeline.query_rewriter,
                "rewrite",
                return_value="What is Machine Learning?"
            ),

            patch.object(
                failure_pipeline.llm.client.models,
                "generate_content",
                side_effect=simulated_gemini_error(403)
            ) as mock_generate,

            patch(
                "core.llm.time.sleep"
            ) as mock_sleep
        ):

            response = client.post(
                "/query",
                json={
                    "question": "What is Machine Learning?",
                    "top_k": 1
                }
            )

            assert response.status_code == 500

            assert response.json()["detail"] == (
                "Question answering failed. Please try again."
            )

            assert mock_generate.call_count == 1

            mock_sleep.assert_not_called()

        print("TEST 2 PASSED: Permanent Gemini error")


        # TEST 3: Backend remains healthy

        response = client.get("/health")

        assert response.status_code == 200

        assert response.json()["status"] == "healthy"

        print("TEST 3 PASSED: Backend health after failure")


        # TEST 4: Index remains intact

        response = client.get("/documents/statistics")

        assert response.status_code == 200

        assert response.json()["unique_documents"] == 1

        assert response.json()["total_indexed_chunks"] > 0

        print("TEST 4 PASSED: Index integrity after failure")


finally:

    app.dependency_overrides.pop(
        get_rag_service,
        None
    )


print("\n" + "=" * 60)
print("All 4 Gemini failure integration tests passed!")
print("=" * 60)