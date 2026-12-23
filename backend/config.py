
from pathlib import Path


# Project root directory

BASE_DIR = Path(__file__).resolve().parent.parent


# Application configuration

APP_NAME = "Deep RAG Engine API"

APP_VERSION = "1.0.0"


# Storage directories

DATA_DIR = BASE_DIR / "data"

DOCUMENTS_DIR = DATA_DIR / "documents"

VECTOR_INDEX_DIR = DATA_DIR / "vector_index"


# Document upload configuration

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt"
}

MAX_UPLOAD_SIZE_MB = 20

MAX_UPLOAD_SIZE_BYTES = (
    MAX_UPLOAD_SIZE_MB * 1024 * 1024
)


# RAG configuration

CHUNK_SIZE = 150

CHUNK_OVERLAP = 30

DEFAULT_TOP_K = 3

MAX_TOP_K = 10

RETRIEVAL_MODE = "hybrid"

ENABLE_RERANKING = True

ENABLE_QUERY_REWRITING = True

ENABLE_RELEVANCE_FILTERING = False

RELEVANCE_THRESHOLD = 0.0

ENABLE_CITATION_VALIDATION = True

ENABLE_GROUNDING_VALIDATION = True


def initialize_directories():

    DOCUMENTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    VECTOR_INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True
    )
