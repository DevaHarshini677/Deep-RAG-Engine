
import re


class CitationNormalizer:

    GROUPED_CITATION_PATTERN = re.compile(
        r"\[\s*Source\s+(\d+)"
        r"((?:\s*,\s*(?:Source\s+)?\d+)+)"
        r"\s*\]",
        re.IGNORECASE
    )

    def normalize(self, answer: str) -> str:

        if not isinstance(answer, str):
            raise TypeError("Answer must be a string")

        def replace_group(match):

            source_ids = [match.group(1)]

            source_ids.extend(
                re.findall(r"\d+", match.group(2))
            )

            return " ".join(
                f"[Source {source_id}]"
                for source_id in source_ids
            )

        normalized_answer = (
            self.GROUPED_CITATION_PATTERN.sub(
                replace_group,
                answer
            )
        )

        return normalized_answer
