
import re
import numpy as np

from rank_bm25 import BM25Okapi


class KeywordSearch:

    def __init__(self):

        self.chunks = []
        self.bm25 = None

    def tokenize(self, text):

        return re.findall(
            r"\b\w+\b",
            text.lower()
        )

    def build_index(self, chunks):

        self.chunks = []
        tokenized_corpus = []

        for chunk in chunks:

            tokens = self.tokenize(
                chunk["text"]
            )

            if tokens:

                self.chunks.append(chunk)

                tokenized_corpus.append(tokens)

        if not tokenized_corpus:

            self.bm25 = None
            return 0

        self.bm25 = BM25Okapi(
            tokenized_corpus
        )

        return len(self.chunks)

    def search(self, query, top_k=3):

        if not query.strip():

            raise ValueError(
                "Query cannot be empty"
            )

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive"
            )

        if self.bm25 is None:

            return []

        query_tokens = self.tokenize(query)

        if not query_tokens:

            return []

        scores = self.bm25.get_scores(
            query_tokens
        )

        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )

        results = []

        for index in ranked_indices:

            score = float(scores[index])

            chunk = self.chunks[int(index)]

            chunk_tokens = set(
                self.tokenize(chunk["text"])
            )

            if not chunk_tokens.intersection(query_tokens):

                continue

            results.append({
                "text": chunk["text"],
                "metadata": chunk["metadata"].copy(),
                "score": score
            })

            if len(results) >= top_k:

                break

        return results

    def get_total_chunks(self):

        return len(self.chunks)
