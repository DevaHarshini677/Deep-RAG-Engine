
import math


class RelevanceFilter:

    def __init__(
        self,
        threshold=0.0,
        score_field="rerank_score"
    ):

        self.threshold = float(threshold)

        if not math.isfinite(self.threshold):

            raise ValueError(
                "Threshold must be finite"
            )

        if not isinstance(score_field, str):

            raise TypeError(
                "Score field must be a string"
            )

        if not score_field.strip():

            raise ValueError(
                "Score field cannot be empty"
            )

        self.score_field = score_field

    def is_relevant(self, result):

        score = result.get(
            self.score_field
        )

        # Reject missing scores

        if score is None:

            return False

        # Reject invalid scores

        try:

            score = float(score)

        except (TypeError, ValueError):

            return False

        if not math.isfinite(score):

            return False

        # Apply relevance threshold

        return score >= self.threshold

    def filter_results(self, results):

        accepted = []

        rejected = []

        for result in results:

            item = result.copy()

            if "metadata" in result:

                item["metadata"] = (
                    result["metadata"].copy()
                )

            relevant = self.is_relevant(
                result
            )

            item["is_relevant"] = relevant

            item["relevance_threshold"] = (
                self.threshold
            )

            if relevant:

                accepted.append(item)

            else:

                rejected.append(item)

        total = len(results)

        accepted_count = len(accepted)

        rejected_count = len(rejected)

        acceptance_rate = (
            accepted_count / total
            if total > 0
            else 0.0
        )

        return {

            "accepted": accepted,

            "rejected": rejected,

            "total_chunks": total,

            "accepted_count": accepted_count,

            "rejected_count": rejected_count,

            "acceptance_rate": acceptance_rate,

            "threshold": self.threshold,

            "score_field": self.score_field
        }

    def get_threshold(self):

        return self.threshold
