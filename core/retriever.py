
from pathlib import Path

from core.document_loader import load_document
from core.text_cleaner import clean_documents
from core.chunking import chunk_documents
from core.smart_chunking import SmartChunker
from core.embeddings import EmbeddingModel
from core.vector_store import VectorStore
from core.keyword_search import KeywordSearch
from core.hybrid_search import HybridSearch
from core.duplicate_detector import DuplicateDetector


class Retriever:

    def __init__(
        self,
        chunk_size=150,
        overlap=30,
        chunking_method="smart",
        retrieval_mode="semantic",
        enable_reranking=False,
        enable_duplicate_detection=True
    ):

        if chunking_method not in {"smart", "fixed"}:
            raise ValueError(
                "Invalid chunking method"
            )

        if retrieval_mode not in {
            "semantic",
            "keyword",
            "hybrid"
        }:
            raise ValueError(
                "Invalid retrieval mode"
            )

        self.chunk_size = chunk_size

        self.overlap = overlap

        self.chunking_method = chunking_method

        self.retrieval_mode = retrieval_mode

        self.enable_reranking = enable_reranking

        self.enable_duplicate_detection = (
            enable_duplicate_detection
        )

        self.embedding_model = EmbeddingModel()

        self.vector_store = VectorStore(
            dimension=self.embedding_model.get_dimension()
        )

        self.smart_chunker = SmartChunker(
            chunk_size=chunk_size,
            overlap=overlap,
            tokenizer=(
                None
                if self.embedding_model.cloud_mode
                else self.embedding_model.model.tokenizer
            ),
            max_tokens=(
                256
                if self.embedding_model.cloud_mode
                else self.embedding_model.model.max_seq_length
            )
        )

        self.keyword_search = KeywordSearch()

        self.hybrid_search = HybridSearch(
            rrf_k=60
        )

        self.reranker = None

        self.duplicate_detector = DuplicateDetector()

        self.skipped_duplicates = 0

        self.last_indexing_result = None

    def rebuild_keyword_index(self):

        return self.keyword_search.build_index(
            self.vector_store.chunks
        )

    def rebuild_duplicate_registry(self):

        self.duplicate_detector.clear()

        records = {}

        for chunk in self.vector_store.chunks:

            metadata = chunk["metadata"]

            file_hash = metadata.get(
                "document_file_hash"
            )

            content_hash = metadata.get(
                "document_content_hash"
            )

            if not file_hash or not content_hash:
                continue

            if content_hash not in records:

                records[content_hash] = {
                    "source": metadata["source"],
                    "file_hash": file_hash,
                    "content_hash": content_hash,
                    "chunk_count": 0
                }

            records[content_hash]["chunk_count"] += 1

        for record in records.values():

            self.duplicate_detector.register_document(
                record["source"],
                record["file_hash"],
                record["content_hash"],
                record["chunk_count"]
            )

        return self.duplicate_detector.get_statistics()

    def skip_duplicate(self, file_path, duplicate):

        self.skipped_duplicates += 1

        self.last_indexing_result = {
            "source": Path(file_path).name,
            "status": "duplicate",
            "duplicate_type": duplicate["duplicate_type"],
            "original_document": duplicate["original_document"],
            "indexed_chunks": 0
        }

        return 0

    def index_document(self, file_path):

        file_path = Path(file_path)

        self.last_indexing_result = None

        # Stage 1: File-level duplicate detection

        file_hash = (
            self.duplicate_detector.calculate_file_hash(
                file_path
            )
        )

        if self.enable_duplicate_detection:

            duplicate = (
                self.duplicate_detector.check_duplicate(
                    file_hash
                )
            )

            if duplicate["is_duplicate"]:

                return self.skip_duplicate(
                    file_path,
                    duplicate
                )

        # Stage 2: Document extraction and cleaning

        documents = load_document(file_path)

        cleaned = clean_documents(documents)

        if not cleaned:

            self.last_indexing_result = {
                "source": file_path.name,
                "status": "empty",
                "duplicate_type": None,
                "original_document": None,
                "indexed_chunks": 0
            }

            return 0

        # Stage 3: Content-level duplicate detection

        content_hash = (
            self.duplicate_detector.calculate_content_hash(
                cleaned
            )
        )

        if self.enable_duplicate_detection:

            duplicate = (
                self.duplicate_detector.check_duplicate(
                    file_hash,
                    content_hash
                )
            )

            if duplicate["is_duplicate"]:

                return self.skip_duplicate(
                    file_path,
                    duplicate
                )

        # Stage 4: Intelligent or fixed chunking

        if self.chunking_method == "smart":

            chunks = (
                self.smart_chunker.chunk_documents(
                    cleaned
                )
            )

        else:

            chunks = chunk_documents(
                cleaned,
                chunk_size=self.chunk_size,
                overlap=self.overlap
            )

            for chunk in chunks:

                chunk["metadata"][
                    "chunking_method"
                ] = "fixed"

        if not chunks:

            self.last_indexing_result = {
                "source": file_path.name,
                "status": "empty",
                "duplicate_type": None,
                "original_document": None,
                "indexed_chunks": 0
            }

            return 0

        if self.embedding_model.cloud_mode:

            if len(chunks) > 200:
                raise ValueError(
                    "Cloud mode supports up to 200 chunks per document."
                )

            if self.get_total_chunks() + len(chunks) > 1000:
                raise ValueError(
                    "Cloud index capacity of 1000 chunks exceeded."
                )

        # Stage 5: Attach persistent fingerprints

        for chunk in chunks:

            chunk["metadata"][
                "document_file_hash"
            ] = file_hash

            chunk["metadata"][
                "document_content_hash"
            ] = content_hash

        # Stage 6: Embedding generation

        embeddings = (
            self.embedding_model.embed_documents(
                chunks
            )
        )

        # Stage 7: Vector indexing

        self.vector_store.add_embeddings(
            embeddings,
            chunks
        )

        self.rebuild_keyword_index()

        # Stage 8: Update duplicate registry

        self.rebuild_duplicate_registry()

        self.last_indexing_result = {
            "source": file_path.name,
            "status": "indexed",
            "duplicate_type": None,
            "original_document": None,
            "indexed_chunks": len(chunks)
        }

        return len(chunks)

    def index_directory(self, directory):

        directory = Path(directory)

        if not directory.is_dir():
            raise NotADirectoryError(directory)

        supported_formats = {
            ".pdf",
            ".docx",
            ".txt"
        }

        total_chunks = 0

        for file_path in sorted(
            directory.iterdir()
        ):

            if (
                file_path.is_file()
                and file_path.suffix.lower()
                in supported_formats
            ):

                count = self.index_document(
                    file_path
                )

                total_chunks += count

                result = self.last_indexing_result

                if result["status"] == "duplicate":

                    original = result[
                        "original_document"
                    ]["source"]

                    print(
                        f"Skipped {file_path.name}: "
                        f"{result['duplicate_type']} duplicate "
                        f"of {original}"
                    )

                elif result["status"] == "empty":

                    print(
                        f"Skipped {file_path.name}: "
                        "No extractable content"
                    )

                else:

                    print(
                        f"Indexed {file_path.name}: "
                        f"{count} chunks"
                    )

        return total_chunks

    def semantic_retrieve(
        self,
        query,
        top_k=3
    ):

        query_embedding = (
            self.embedding_model.embed_query(
                query
            )
        )

        return self.vector_store.search(
            query_embedding,
            top_k=top_k
        )

    def keyword_retrieve(
        self,
        query,
        top_k=3
    ):

        return self.keyword_search.search(
            query,
            top_k=top_k
        )

    def hybrid_retrieve(
        self,
        query,
        top_k=3
    ):

        candidate_k = max(
            top_k * 3,
            10
        )

        semantic_results = (
            self.semantic_retrieve(
                query,
                top_k=candidate_k
            )
        )

        keyword_results = (
            self.keyword_retrieve(
                query,
                top_k=candidate_k
            )
        )

        return self.hybrid_search.fuse(
            semantic_results,
            keyword_results,
            top_k=top_k
        )

    def rerank_results(
        self,
        query,
        results,
        top_k=3
    ):

        if not results:
            return []

        if self.embedding_model.cloud_mode:
            raise RuntimeError(
                "Cross-Encoder reranking is disabled in cloud mode"
            )

        if self.reranker is None:
            from core.reranker import Reranker

            self.reranker = Reranker()

        return self.reranker.rerank(
            query,
            results,
            top_k=top_k
        )

    def retrieve(
        self,
        query,
        top_k=3,
        mode=None,
        rerank=None,
        rerank_query=None
    ):

        if not query.strip():
            raise ValueError(
                "Query cannot be empty"
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive"
            )

        if mode is None:
            mode = self.retrieval_mode

        if rerank is None:
            rerank = self.enable_reranking

        candidate_k = (
            max(top_k * 3, 10)
            if rerank
            else top_k
        )

        if mode == "semantic":

            results = self.semantic_retrieve(
                query,
                top_k=candidate_k
            )

        elif mode == "keyword":

            results = self.keyword_retrieve(
                query,
                top_k=candidate_k
            )

        elif mode == "hybrid":

            results = self.hybrid_retrieve(
                query,
                top_k=candidate_k
            )

        else:

            raise ValueError(
                "Invalid retrieval mode"
            )

        if rerank:

            if rerank_query is None:
                rerank_query = query

            return self.rerank_results(
                rerank_query,
                results,
                top_k=top_k
            )

        return results[:top_k]

    def save_index(
        self,
        directory="data/vector_index"
    ):

        self.vector_store.save(directory)

    def load_index(
        self,
        directory="data/vector_index"
    ):

        self.vector_store.load(directory)

        self.rebuild_keyword_index()

        self.rebuild_duplicate_registry()

        self.skipped_duplicates = 0

        self.last_indexing_result = None

    def get_total_chunks(self):

        return self.vector_store.get_total_vectors()

    def get_last_indexing_result(self):

        return self.last_indexing_result

    def get_duplicate_statistics(self):

        statistics = (
            self.duplicate_detector.get_statistics()
        )

        statistics["skipped_duplicates"] = (
            self.skipped_duplicates
        )

        statistics["duplicate_detection_enabled"] = (
            self.enable_duplicate_detection
        )

        statistics["total_indexed_chunks"] = (
            self.get_total_chunks()
        )

        statistics["untracked_chunks"] = sum(
            1
            for chunk in self.vector_store.chunks
            if not chunk["metadata"].get(
                "document_file_hash"
            )
            or not chunk["metadata"].get(
                "document_content_hash"
            )
        )

        return statistics
