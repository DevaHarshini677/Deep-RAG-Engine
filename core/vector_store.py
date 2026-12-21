
import json
from pathlib import Path

import faiss
import numpy as np


class VectorStore:

    def __init__(self, dimension=384):

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks = []

    def add_embeddings(self, embeddings, chunks):

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be 2D")

        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch")

        if len(embeddings) != len(chunks):
            raise ValueError("Embeddings and chunks mismatch")

        if len(chunks) == 0:
            return

        embeddings = np.ascontiguousarray(embeddings)

        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query_embedding, top_k=3):

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if self.index.ntotal == 0:
            return []

        query = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        if query.shape != (self.dimension,):
            raise ValueError("Invalid query embedding shape")

        query = query.reshape(1, -1)

        top_k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(query, top_k)

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index == -1:
                continue

            chunk = self.chunks[int(index)]

            results.append({
                "text": chunk["text"],
                "metadata": chunk["metadata"].copy(),
                "score": float(score)
            })

        return results

    def save(self, directory="data/vector_index"):

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        faiss.write_index(
            self.index,
            str(directory / "index.faiss")
        )

        with open(
            directory / "chunks.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.chunks,
                file,
                indent=4,
                ensure_ascii=False
            )

    def load(self, directory="data/vector_index"):

        directory = Path(directory)

        index = faiss.read_index(
            str(directory / "index.faiss")
        )

        with open(
            directory / "chunks.json",
            "r",
            encoding="utf-8"
        ) as file:

            chunks = json.load(file)

        if index.d != self.dimension:
            raise ValueError("Index dimension mismatch")

        if index.ntotal != len(chunks):
            raise ValueError("Index and metadata mismatch")

        self.index = index
        self.chunks = chunks

    def get_total_vectors(self):

        return self.index.ntotal
