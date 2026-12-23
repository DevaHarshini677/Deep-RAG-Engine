from pathlib import Path
from threading import RLock

from backend.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    DEFAULT_TOP_K,
    RETRIEVAL_MODE,
    ENABLE_RERANKING,
    ENABLE_QUERY_REWRITING,
    ENABLE_RELEVANCE_FILTERING,
    RELEVANCE_THRESHOLD,
    ENABLE_CITATION_VALIDATION,
    ENABLE_GROUNDING_VALIDATION,
    VECTOR_INDEX_DIR,
    initialize_directories
)

from core.rag_pipeline import RAGPipeline


class RAGService:

    def __init__(self):

        self._pipeline = None

        self._lock = RLock()


    # Initialize the RAG pipeline only when needed

    def initialize(self):

        with self._lock:

            if self._pipeline is not None:

                return self._pipeline

            initialize_directories()

            pipeline = RAGPipeline(
                chunk_size=CHUNK_SIZE,
                overlap=CHUNK_OVERLAP,
                retrieval_mode=RETRIEVAL_MODE,
                enable_reranking=ENABLE_RERANKING,
                enable_query_rewriting=(
                    ENABLE_QUERY_REWRITING
                ),
                enable_relevance_filtering=(
                    ENABLE_RELEVANCE_FILTERING
                ),
                relevance_threshold=(
                    RELEVANCE_THRESHOLD
                ),
                enable_citation_validation=(
                    ENABLE_CITATION_VALIDATION
                ),
                enable_grounding_validation=(
                    ENABLE_GROUNDING_VALIDATION
                )
            )

            self._pipeline = pipeline

            return self._pipeline


    # Check pipeline initialization

    def is_initialized(self):

        with self._lock:

            return self._pipeline is not None


    # Index an individual document

    def index_document(self, file_path):

        with self._lock:

            pipeline = self.initialize()

            pipeline.index_document(file_path)

            return pipeline.get_last_indexing_result()


    # Index multiple documents

    def index_directory(self, directory):

        with self._lock:

            pipeline = self.initialize()

            return pipeline.index_directory(
                directory
            )


    # Ask a document-based question

    def ask(self, question, top_k=DEFAULT_TOP_K):

        with self._lock:

            pipeline = self.initialize()

            return pipeline.ask(
                question,
                top_k=top_k
            )


    # Get total indexed chunks

    def get_total_chunks(self):

        with self._lock:

            pipeline = self.initialize()

            return pipeline.get_total_chunks()


    # Get duplicate detection statistics

    def get_statistics(self):

        with self._lock:

            pipeline = self.initialize()

            return pipeline.get_duplicate_statistics()


    # List registered documents

    def get_documents(self):

        with self._lock:

            pipeline = self.initialize()

            registry = (
                pipeline.retriever
                .duplicate_detector.content_hashes
            )

            documents = []

            for record in registry.values():

                source = record["source"]

                file_type = (
                    Path(source)
                    .suffix.lower()
                    .lstrip(".")
                )

                documents.append({

                    "document_id": record["file_hash"],

                    "source": source,

                    "file_type": file_type,

                    "chunk_count": record["chunk_count"]
                })

            documents.sort(
                key=lambda document: (
                    document["source"].lower(),
                    document["document_id"]
                )
            )

            statistics = (
                pipeline.get_duplicate_statistics()
            )

            return {

                "total_documents": len(documents),

                "total_indexed_chunks": (
                    pipeline.get_total_chunks()
                ),

                "untracked_chunks": (
                    statistics["untracked_chunks"]
                ),

                "documents": documents
            }


    # Save the vector index

    def save_index(self, directory=VECTOR_INDEX_DIR):

        with self._lock:

            pipeline = self.initialize()

            pipeline.save_index(directory)

            return {
                "status": "success",
                "message": "Index saved successfully",
                "total_indexed_chunks": (
                    pipeline.get_total_chunks()
                )
            }


    # Load the vector index

    def load_index(self, directory=VECTOR_INDEX_DIR):

        with self._lock:

            pipeline = self.initialize()

            pipeline.load_index(directory)

            return {
                "status": "success",
                "message": "Index loaded successfully",
                "total_indexed_chunks": (
                    pipeline.get_total_chunks()
                )
            }


# Shared service instance

rag_service = RAGService()


def get_rag_service():

    return rag_service