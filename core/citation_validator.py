
import re


class CitationValidator:

    INSUFFICIENT_RESPONSE = (
        "The provided documents do not contain "
        "sufficient information to answer this question."
    )

    def __init__(self, require_citations=True):

        self.require_citations = require_citations

        self.citation_pattern = re.compile(
            r"\[Source\s+([0-9]+)\]",
            flags=re.IGNORECASE
        )

        self.source_pattern = re.compile(
            r"\[Source\b[^\]]*\]",
            flags=re.IGNORECASE
        )

    def normalize_answer(self, answer):

        if not isinstance(answer, str):

            raise TypeError(
                "Answer must be a string"
            )

        return re.sub(
            r"\s+",
            " ",
            answer
        ).strip()

    def is_abstention(self, answer):

        normalized = self.normalize_answer(
            answer
        )

        return (
            normalized.casefold()
            == self.INSUFFICIENT_RESPONSE.casefold()
        )

    def extract_citations(self, answer):

        citations = [

            int(match.group(1))

            for match in
            self.citation_pattern.finditer(answer)
        ]

        return citations

    def find_malformed_citations(self, answer):

        malformed = []

        for match in self.source_pattern.finditer(
            answer
        ):

            citation = match.group(0)

            if not self.citation_pattern.fullmatch(
                citation
            ):

                malformed.append(citation)

        # Detect unfinished source references

        unfinished = re.findall(
            r"\[Source\b[^\]]*$",
            answer,
            flags=re.IGNORECASE
        )

        malformed.extend(unfinished)

        return list(dict.fromkeys(malformed))

    def validate(self, answer, results):

        normalized = self.normalize_answer(
            answer
        )

        available_sources = len(results)

        errors = []

        abstention = self.is_abstention(
            normalized
        )

        all_citations = self.extract_citations(
            normalized
        )

        unique_citations = list(
            dict.fromkeys(all_citations)
        )

        valid_citations = []

        invalid_citations = []

        for source_id in unique_citations:

            if 1 <= source_id <= available_sources:

                valid_citations.append(source_id)

            else:

                invalid_citations.append(source_id)

        malformed_citations = (
            self.find_malformed_citations(
                normalized
            )
        )

        missing_citations = (
            self.require_citations
            and not abstention
            and not valid_citations
        )

        if not normalized:

            errors.append("empty_answer")

        if invalid_citations:

            errors.append(
                "invalid_source_identifiers"
            )

        if malformed_citations:

            errors.append(
                "malformed_citations"
            )

        if missing_citations:

            errors.append(
                "missing_valid_citations"
            )

        if not results and not abstention:

            errors.append(
                "no_available_context"
            )

        citation_count = len(all_citations)

        duplicate_count = (
            citation_count
            - len(unique_citations)
        )

        valid_occurrences = sum(

            1 for source_id in all_citations

            if 1 <= source_id <= available_sources
        )

        total_references = (
            citation_count
            + len(malformed_citations)
        )

        citation_validity_rate = (

            valid_occurrences / total_references

            if total_references > 0

            else None
        )

        return {

            "is_valid": len(errors) == 0,

            "is_abstention": abstention,

            "available_sources": available_sources,

            "citation_count": citation_count,

            "unique_citation_count": len(
                unique_citations
            ),

            "duplicate_citation_count": (
                duplicate_count
            ),

            "valid_citations": valid_citations,

            "invalid_citations": invalid_citations,

            "malformed_citations": (
                malformed_citations
            ),

            "missing_citations": missing_citations,

            "citation_validity_rate": (
                citation_validity_rate
            ),

            "errors": errors
        }

    def resolve_sources(self, validation, results):

        if not validation["is_valid"]:

            return []

        sources = []

        for source_id in validation["valid_citations"]:

            result = results[source_id - 1]

            source = result.copy()

            source["metadata"] = (
                result["metadata"].copy()
            )

            source["source_id"] = source_id

            sources.append(source)

        return sources
