from types import SimpleNamespace
from unittest.mock import patch, call

from google.genai import errors

from core.llm import GeminiLLM


print("=" * 60)
print("GEMINI LLM AND RETRY TESTS")
print("=" * 60)


def create_api_error(status_code):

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
                "message": "Simulated API error"
            }
        }
    )


def mock_response(text="RAG combines retrieval and generation."):

    return SimpleNamespace(text=text)


llm = GeminiLLM()

prompt = "Explain Retrieval-Augmented Generation."

print("\nModel:", llm.get_model_name())


# TEST 1: Successful answer generation

with (
    patch.object(
        llm.client.models,
        "generate_content",
        return_value=mock_response()
    ) as mock_generate,

    patch("core.llm.time.sleep") as mock_sleep
):

    response = llm.generate(prompt)

    assert isinstance(response, str)

    assert len(response.strip()) > 0

    assert mock_generate.call_count == 1

    mock_sleep.assert_not_called()

print("\nTEST 1 PASSED: Successful answer generation")


# TEST 2: Empty prompt validation

with patch.object(
    llm.client.models,
    "generate_content"
) as mock_generate:

    for invalid_prompt in ["", "   ", "\n"]:

        try:

            llm.generate(invalid_prompt)

        except ValueError:
            pass

        else:

            raise AssertionError(
                "Empty prompt should raise ValueError"
            )

    mock_generate.assert_not_called()

print("TEST 2 PASSED: Empty prompt validation")


# TEST 3: Recovery from HTTP 500

with (
    patch.object(
        llm.client.models,
        "generate_content",
        side_effect=[
            create_api_error(500),
            mock_response()
        ]
    ) as mock_generate,

    patch("core.llm.time.sleep") as mock_sleep
):

    response = llm.generate(prompt)

    assert response == (
        "RAG combines retrieval and generation."
    )

    assert mock_generate.call_count == 2

    mock_sleep.assert_called_once_with(1.0)

print("TEST 3 PASSED: HTTP 500 recovery")


# TEST 4: Recovery from HTTP 503

with (
    patch.object(
        llm.client.models,
        "generate_content",
        side_effect=[
            create_api_error(503),
            mock_response()
        ]
    ) as mock_generate,

    patch("core.llm.time.sleep") as mock_sleep
):

    response = llm.generate(prompt)

    assert response

    assert mock_generate.call_count == 2

    mock_sleep.assert_called_once_with(1.0)

print("TEST 4 PASSED: HTTP 503 recovery")


# TEST 5: Recovery from HTTP 429

with (
    patch.object(
        llm.client.models,
        "generate_content",
        side_effect=[
            create_api_error(429),
            mock_response()
        ]
    ) as mock_generate,

    patch("core.llm.time.sleep") as mock_sleep
):

    response = llm.generate(prompt)

    assert response

    assert mock_generate.call_count == 2

    mock_sleep.assert_called_once_with(1.0)

print("TEST 5 PASSED: HTTP 429 recovery")


# TEST 6: Exponential backoff

with (
    patch.object(
        llm.client.models,
        "generate_content",
        side_effect=[
            create_api_error(502),
            create_api_error(504),
            mock_response()
        ]
    ) as mock_generate,

    patch("core.llm.time.sleep") as mock_sleep
):

    response = llm.generate(prompt)

    assert response

    assert mock_generate.call_count == 3

    assert mock_sleep.call_args_list == [
        call(1.0),
        call(2.0)
    ]

print("TEST 6 PASSED: Exponential backoff")


# TEST 7: Maximum retry attempts

with (
    patch.object(
        llm.client.models,
        "generate_content",
        side_effect=create_api_error(503)
    ) as mock_generate,

    patch("core.llm.time.sleep") as mock_sleep
):

    try:

        llm.generate(prompt)

    except errors.APIError as error:

        assert error.code == 503

    else:

        raise AssertionError(
            "APIError should be raised after retries"
        )

    assert mock_generate.call_count == 3

    assert mock_sleep.call_args_list == [
        call(1.0),
        call(2.0)
    ]

print("TEST 7 PASSED: Maximum retry attempts")


# TEST 8: Permanent errors must not retry

for status_code in [400, 401, 403, 404]:

    with (
        patch.object(
            llm.client.models,
            "generate_content",
            side_effect=create_api_error(status_code)
        ) as mock_generate,

        patch("core.llm.time.sleep") as mock_sleep
    ):

        try:

            llm.generate(prompt)

        except errors.APIError as error:

            assert error.code == status_code

        else:

            raise AssertionError(
                "Permanent error should be raised"
            )

        assert mock_generate.call_count == 1

        mock_sleep.assert_not_called()

print("TEST 8 PASSED: Permanent error protection")


# TEST 9: Empty Gemini response

for empty_response in [None, "", "   "]:

    with (
        patch.object(
            llm.client.models,
            "generate_content",
            return_value=mock_response(
                empty_response
            )
        ) as mock_generate,

        patch("core.llm.time.sleep") as mock_sleep
    ):

        try:

            llm.generate(prompt)

        except RuntimeError as error:

            assert str(error) == (
                "Gemini returned an empty response"
            )

        else:

            raise AssertionError(
                "Empty response should raise RuntimeError"
            )

        assert mock_generate.call_count == 1

        mock_sleep.assert_not_called()

print("TEST 9 PASSED: Empty response protection")


# TEST 10: Invalid prompt type

with patch.object(
    llm.client.models,
    "generate_content"
) as mock_generate:

    for invalid_prompt in [None, 123, []]:

        try:

            llm.generate(invalid_prompt)

        except TypeError:
            pass

        else:

            raise AssertionError(
                "Invalid prompt type should raise TypeError"
            )

    mock_generate.assert_not_called()

print("TEST 10 PASSED: Invalid prompt type")


# TEST 11: Custom retry configuration

custom_llm = GeminiLLM(
    max_attempts=2,
    initial_retry_delay=0.5,
    backoff_multiplier=2.0
)

with (
    patch.object(
        custom_llm.client.models,
        "generate_content",
        side_effect=create_api_error(500)
    ) as mock_generate,

    patch("core.llm.time.sleep") as mock_sleep
):

    try:

        custom_llm.generate(prompt)

    except errors.APIError as error:

        assert error.code == 500

    else:

        raise AssertionError(
            "APIError should be raised"
        )

    assert mock_generate.call_count == 2

    mock_sleep.assert_called_once_with(0.5)

print("TEST 11 PASSED: Custom retry configuration")


# TEST 12: Invalid retry configuration

invalid_configurations = [
    {"max_attempts": 0},
    {"initial_retry_delay": -1},
    {"backoff_multiplier": 0.5}
]

for configuration in invalid_configurations:

    try:

        GeminiLLM(**configuration)

    except ValueError:
        pass

    else:

        raise AssertionError(
            "Invalid retry configuration was accepted"
        )

print("TEST 12 PASSED: Retry configuration validation")


print("\n" + "=" * 60)
print("All 12 Gemini LLM and retry tests passed!")
print("=" * 60)