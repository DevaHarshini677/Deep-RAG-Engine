
from sentence_transformers import CrossEncoder


class Reranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L6-v2"
    ):

        self.model_name = model_name

        self.model = CrossEncoder(
            model_name,
            device="cpu",
            max_length=512
        )

    def rerank(self, query, results, top_k=3):

        if not query.strip():

            raise ValueError(
                "Query cannot be empty"
            )

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive"
            )

        if not results:

            return []

        # Create query-document pairs

        pairs = [
            (query, result["text"])
            for result in results
        ]

        # Generate relevance scores

        scores = self.model.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False,
            convert_to_numpy=True
        )

        reranked_results = []

        for result, score in zip(
            results,
            scores
        ):

            item = result.copy()

            item["metadata"] = (
                result["metadata"].copy()
            )

            item["retrieval_score"] = (
                result["score"]
            )

            item["rerank_score"] = float(score)

            reranked_results.append(item)

        # Sort by Cross-Encoder relevance

        reranked_results.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        # Assign new ranking positions

        for rank, result in enumerate(
            reranked_results,
            start=1
        ):

            result["rerank_rank"] = rank

        return reranked_results[:top_k]

    def get_model_name(self):

        return self.model_name
