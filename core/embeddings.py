
import numpy as np
import os
from dotenv import load_dotenv

load_dotenv()


class EmbeddingModel:

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):
        self.cloud_mode = (
            os.getenv("DEEP_RAG_MODE", "local").lower()
            == "cloud"
        )

        if self.cloud_mode:
            from google import genai

            api_key = os.getenv("GEMINI_API_KEY")

            if not api_key:
                raise ValueError("Gemini API key is missing")

            self.client = genai.Client(api_key=api_key)

            self.model_name = os.getenv(
                "GEMINI_EMBEDDING_MODEL",
                "gemini-embedding-001"
            )

            self.dimension = 768
            self.model = None
            return

        from sentence_transformers import SentenceTransformer

        self.model_name = model_name

        # Load the pretrained model on CPU
        self.model = SentenceTransformer(
            model_name,
            device="cpu"
        )

        self.dimension = (
            self.model.get_embedding_dimension()
        )

    def embed_texts(self, texts):

        if not texts:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32
            )

        if self.cloud_mode:
            return self._embed_cloud(
                texts,
                task_type="RETRIEVAL_DOCUMENT"
            )

        embeddings = self.model.encode(
            texts,
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return embeddings.astype(np.float32)

    def embed_documents(self, chunks):

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        return self.embed_texts(texts)

    def embed_query(self, query):

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if self.cloud_mode:
            return self._embed_cloud(
                [query],
                task_type="RETRIEVAL_QUERY"
            )[0]

        return self.embed_texts([query])[0]

    def _embed_cloud(self, texts, task_type):

        from google.genai import types

        vectors = []

        for start in range(0, len(texts), 16):

            batch = texts[start:start + 16]

            response = self.client.models.embed_content(
                model=self.model_name,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.dimension
                )
            )

            if len(response.embeddings or []) != len(batch):
                raise RuntimeError(
                    "Unexpected embedding response count"
                )

            vectors.extend(
                item.values
                for item in response.embeddings
            )

        embeddings = np.asarray(
            vectors,
            dtype=np.float32
        )

        if embeddings.shape != (len(texts), self.dimension):
            raise RuntimeError(
                "Invalid embedding dimensions"
            )

        if not np.isfinite(embeddings).all():
            raise RuntimeError(
                "Invalid embedding values"
            )

        norms = np.linalg.norm(
            embeddings,
            axis=1,
            keepdims=True
        )

        if np.any(norms == 0):
            raise RuntimeError(
                "Zero-length embedding"
            )

        return embeddings / norms

    def get_dimension(self):

        return self.dimension

