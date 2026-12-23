import os
import time
import logging

from dotenv import load_dotenv
from google import genai
from google.genai import types, errors


logger = logging.getLogger(__name__)


class GeminiLLM:

    RETRYABLE_STATUS_CODES = {
        429,
        500,
        502,
        503,
        504
    }

    def __init__(
        self,
        model_name=None,
        max_attempts=3,
        initial_retry_delay=1.0,
        backoff_multiplier=2.0
    ):

        load_dotenv()

        self.api_key = os.getenv("GEMINI_API_KEY")

        if not self.api_key:
            raise ValueError("Gemini API key is missing")

        if max_attempts < 1:
            raise ValueError(
                "Maximum attempts must be at least 1"
            )

        if initial_retry_delay < 0:
            raise ValueError(
                "Retry delay cannot be negative"
            )

        if backoff_multiplier < 1:
            raise ValueError(
                "Backoff multiplier must be at least 1"
            )

        self.model_name = model_name or os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        )

        self.max_attempts = max_attempts

        self.initial_retry_delay = initial_retry_delay

        self.backoff_multiplier = backoff_multiplier

        self.client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(
                    attempts=1
                )
            )
        )

    def generate(self, prompt):

        if not isinstance(prompt, str):
            raise TypeError(
                "Prompt must be a string"
            )

        if not prompt.strip():
            raise ValueError(
                "Prompt cannot be empty"
            )

        retry_delay = self.initial_retry_delay

        for attempt in range(
            1,
            self.max_attempts + 1
        ):

            try:

                response = (
                    self.client.models.generate_content(
                        model=self.model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            temperature=0.2,
                            max_output_tokens=2048
                        )
                    )
                )

                if (
                    not response.text
                    or not response.text.strip()
                ):

                    raise RuntimeError(
                        "Gemini returned an empty response"
                    )

                return response.text.strip()

            except errors.APIError as error:

                status_code = getattr(
                    error,
                    "code",
                    None
                )

                is_retryable = (
                    status_code
                    in self.RETRYABLE_STATUS_CODES
                )

                if not is_retryable:

                    logger.error(
                        "Gemini request failed with "
                        "non-retryable status: %s",
                        status_code
                    )

                    raise

                if attempt >= self.max_attempts:

                    logger.error(
                        "Gemini request failed after "
                        "%s attempts. Status: %s",
                        attempt,
                        status_code
                    )

                    raise

                logger.warning(
                    "Gemini temporary error: %s. "
                    "Attempt %s/%s failed. "
                    "Retrying in %.1f seconds.",
                    status_code,
                    attempt,
                    self.max_attempts,
                    retry_delay
                )

                time.sleep(retry_delay)

                retry_delay *= (
                    self.backoff_multiplier
                )

    def get_model_name(self):

        return self.model_name