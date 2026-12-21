
class HybridSearch:

    def __init__(self, rrf_k=60):

        if rrf_k <= 0:
            raise ValueError(
                "RRF constant must be positive"
            )

        self.rrf_k = rrf_k

    def fuse(
        self,
        semantic_results,
        keyword_results,
        top_k=3
    ):

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive"
            )

        fused = {}

        retrieval_methods = [
            ("semantic", semantic_results),
            ("keyword", keyword_results)
        ]

        for method, results in retrieval_methods:

            seen = set()

            for rank, result in enumerate(
                results,
                start=1
            ):

                chunk_id = result["metadata"]["chunk_id"]

                if chunk_id in seen:
                    continue

                seen.add(chunk_id)

                if chunk_id not in fused:

                    fused[chunk_id] = {
                        "text": result["text"],
                        "metadata": result["metadata"].copy(),
                        "score": 0.0,
                        "semantic_score": None,
                        "keyword_score": None,
                        "semantic_rank": None,
                        "keyword_rank": None
                    }

                contribution = 1 / (
                    self.rrf_k + rank
                )

                fused[chunk_id]["score"] += contribution

                fused[chunk_id][
                    f"{method}_score"
                ] = result["score"]

                fused[chunk_id][
                    f"{method}_rank"
                ] = rank

        ranked_results = sorted(
            fused.values(),
            key=lambda item: item["score"],
            reverse=True
        )

        return ranked_results[:top_k]
