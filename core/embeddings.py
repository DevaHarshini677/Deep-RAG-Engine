
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):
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

        return self.embed_texts([query])[0]

    def get_dimension(self):

        return self.dimension

