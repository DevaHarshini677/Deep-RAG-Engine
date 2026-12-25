
import os
import requests


# --------------------------------------------------
# API Configuration
# --------------------------------------------------

DEFAULT_API_URL = "http://127.0.0.1:8000"

MAX_UPLOAD_SIZE_MB = (
    5 if os.getenv("DEEP_RAG_MODE", "local").lower()
    == "cloud" else 20
)
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".docx"}


# --------------------------------------------------
# Custom API Exception
# --------------------------------------------------

class APIClientError(Exception):

    def __init__(self, message, status_code=None):

        super().__init__(message)

        self.status_code = status_code


# --------------------------------------------------
# Deep RAG API Client
# --------------------------------------------------

class DeepRAGClient:

    def __init__(self, base_url=None):

        self.base_url = (
            base_url
            or os.getenv("DEEP_RAG_API_URL")
            or DEFAULT_API_URL
        ).rstrip("/")

        self.api_token = os.getenv(
            "DEEP_RAG_API_TOKEN", ""
        )

        self.connect_timeout = 15

        self.default_timeout = 120

        self.query_timeout = 300

        self.upload_timeout = 180


    # ----------------------------------------------
    # Internal Request Handler
    # ----------------------------------------------

    def _request(
        self,
        method,
        endpoint,
        timeout=None,
        **kwargs
    ):

        url = f"{self.base_url}{endpoint}"

        headers = dict(kwargs.pop("headers", {}) or {})

        if self.api_token:
            headers["X-API-Key"] = self.api_token

        kwargs["headers"] = headers
        kwargs["allow_redirects"] = False

        try:

            response = requests.request(
                method=method,
                url=url,
                timeout=(
                    self.connect_timeout,
                    timeout or self.default_timeout
                ),
                **kwargs
            )

        except requests.exceptions.Timeout as error:

            raise APIClientError(
                "The backend request timed out."
            ) from error

        except requests.exceptions.ConnectionError as error:

            raise APIClientError(
                "Unable to connect to the backend. "
                "Make sure FastAPI is running."
            ) from error

        except requests.exceptions.RequestException as error:

            raise APIClientError(
                "An unexpected network error occurred."
            ) from error


        # Handle unsuccessful HTTP responses

        if not response.ok:

            try:

                error_data = response.json()

                if isinstance(error_data, dict):

                    detail = error_data.get(
                        "detail",
                        "Backend request failed."
                    )

                else:

                    detail = "Backend request failed."

            except ValueError:

                detail = f"Backend returned HTTP {response.status_code} with a non-JSON response."

            if isinstance(detail, list):

                messages = []

                for item in detail:

                    if isinstance(item, dict):

                        messages.append(
                            item.get(
                                "msg",
                                "Validation error"
                            )
                        )

                detail = (
                    "; ".join(messages)
                    or "Request validation failed."
                )

            raise APIClientError(
                str(detail),
                status_code=response.status_code
            )


        # Validate JSON response

        try:

            result = response.json()

        except ValueError as error:

            raise APIClientError(
                "Backend returned invalid JSON."
            ) from error

        if not isinstance(result, dict):

            raise APIClientError(
                "Unexpected backend response format."
            )

        return result


    # ----------------------------------------------
    # General API
    # ----------------------------------------------

    def get_root(self):

        return self._request(
            "GET",
            "/",
            timeout=10
        )


    # ----------------------------------------------
    # Health API
    # ----------------------------------------------

    def health_check(self):

        return self._request(
            "GET",
            "/health",
            timeout=120
        )


    def is_backend_available(self):

        try:

            result = self.health_check()

            return result.get("status") == "healthy"

        except APIClientError:

            return False


    # ----------------------------------------------
    # Document Upload API
    # ----------------------------------------------

    def upload_document(
        self,
        filename,
        content,
        content_type="application/octet-stream"
    ):

        if not filename or not filename.strip():

            raise APIClientError(
                "Filename cannot be empty."
            )

        extension = os.path.splitext(filename)[1].lower()

        if extension not in ALLOWED_EXTENSIONS:

            raise APIClientError(
                "Only PDF, TXT and DOCX files are supported."
            )

        if not isinstance(content, bytes):

            raise APIClientError(
                "Document content must be bytes."
            )

        if not content:

            raise APIClientError(
                "The uploaded document is empty."
            )

        if len(content) > MAX_UPLOAD_SIZE_BYTES:

            raise APIClientError(
                f"File exceeds the {MAX_UPLOAD_SIZE_MB} MB limit."
            )

        files = {
            "file": (
                filename,
                content,
                content_type
            )
        }

        return self._request(
            "POST",
            "/documents/upload",
            timeout=self.upload_timeout,
            files=files
        )


    # ----------------------------------------------
    # Document Management API
    # ----------------------------------------------

    def get_documents(self):

        return self._request(
            "GET",
            "/documents"
        )


    def get_statistics(self):

        return self._request(
            "GET",
            "/documents/statistics"
        )


    # ----------------------------------------------
    # Question Answering API
    # ----------------------------------------------

    def ask_question(self, question, top_k=3):

        if not isinstance(question, str):

            raise APIClientError(
                "Question must be a string."
            )

        question = question.strip()

        if not question:

            raise APIClientError(
                "Question cannot be empty."
            )

        if len(question) > 2000:

            raise APIClientError(
                "Question cannot exceed 2000 characters."
            )

        if (
            type(top_k) is not int
            or not 1 <= top_k <= 10
        ):

            raise APIClientError(
                "Top K must be an integer between 1 and 10."
            )

        payload = {
            "question": question,
            "top_k": top_k
        }

        return self._request(
            "POST",
            "/query",
            timeout=self.query_timeout,
            json=payload
        )


    # ----------------------------------------------
    # Index Management API
    # ----------------------------------------------

    def save_index(self):

        return self._request(
            "POST",
            "/index/save"
        )


    def load_index(self):

        return self._request(
            "POST",
            "/index/load"
        )
