
from pathlib import Path

from core.document_loader import load_document
from core.text_cleaner import clean_documents
from core.chunking import chunk_documents
from core.embeddings import EmbeddingModel
from core.vector_store import VectorStore


class Retriever:

    def __init__(self, chunk_size=150, overlap=30):

        self.chunk_size = chunk_size
        self.overlap = overlap

        self.embedding_model = EmbeddingModel()

        self.vector_store = VectorStore(
            dimension=self.embedding_model.get_dimension()
        )

    def index_document(self, file_path):

        # Load document
        documents = load_document(file_path)

        # Clean extracted text
        cleaned = clean_documents(documents)

        # Generate chunks
        chunks = chunk_documents(
            cleaned,
            chunk_size=self.chunk_size,
            overlap=self.overlap
        )

        if not chunks:
            return 0

        # Generate embeddings
        embeddings = self.embedding_model.embed_documents(
            chunks
        )

        # Store embeddings and metadata
        self.vector_store.add_embeddings(
            embeddings,
            chunks
        )

        return len(chunks)

    def index_directory(self, directory):

        directory = Path(directory)

        if not directory.is_dir():
            raise NotADirectoryError(directory)

        supported_formats = {
            ".pdf", ".docx", ".txt"
        }

        total_chunks = 0

        for file_path in sorted(directory.iterdir()):

            if (
                file_path.is_file()
                and file_path.suffix.lower()
                in supported_formats
            ):

                count = self.index_document(file_path)

                total_chunks += count

                print(
                    f"Indexed {file_path.name}: "
                    f"{count} chunks"
                )

        return total_chunks

    def retrieve(self, query, top_k=3):

        query_embedding = (
            self.embedding_model.embed_query(query)
        )

        results = self.vector_store.search(
            query_embedding,
            top_k=top_k
        )

        return results

    def save_index(self, directory="data/vector_index"):

        self.vector_store.save(directory)

    def load_index(self, directory="data/vector_index"):

        self.vector_store.load(directory)

    def get_total_chunks(self):

        return self.vector_store.get_total_vectors()
