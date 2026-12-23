from core.retriever import Retriever
from core.llm import GeminiLLM
from core.prompt_builder import PromptBuilder
from core.query_rewriter import QueryRewriter
from core.relevance_filter import RelevanceFilter
from core.citation_normalizer import CitationNormalizer
from core.citation_validator import CitationValidator
from core.grounding_validator import GroundingValidator


class RAGPipeline:

    CITATION_FAILURE_RESPONSE = (
        "The generated answer could not be "
        "validated against the provided source "
        "references. Please rephrase your question."
    )

    GROUNDING_FAILURE_RESPONSE = (
        "The generated answer could not be fully "
        "supported by the cited document evidence. "
        "Please rephrase your question or provide "
        "additional relevant documents."
    )

    GROUNDING_ERROR_RESPONSE = (
        "The generated answer could not be verified "
        "because grounding validation failed. "
        "Please try again."
    )

    def __init__(
        self,
        chunk_size=150,
        overlap=30,
        retrieval_mode="hybrid",
        enable_reranking=True,
        enable_query_rewriting=True,
        enable_relevance_filtering=None,
        relevance_threshold=0.0,
        enable_citation_validation=True,
        enable_grounding_validation=None
    ):

        if enable_relevance_filtering is None:
            enable_relevance_filtering = (
                enable_reranking
            )

        if (
            enable_relevance_filtering
            and not enable_reranking
        ):
            raise ValueError(
                "Relevance filtering requires reranking"
            )

        if enable_grounding_validation is None:
            enable_grounding_validation = (
                enable_citation_validation
            )

        if (
            enable_grounding_validation
            and not enable_citation_validation
        ):
            raise ValueError(
                "Grounding validation requires "
                "citation validation"
            )

        self.retriever = Retriever(
            chunk_size=chunk_size,
            overlap=overlap,
            retrieval_mode=retrieval_mode,
            enable_reranking=enable_reranking
        )

        self.llm = GeminiLLM()

        self.prompt_builder = PromptBuilder()

        self.enable_query_rewriting = (
            enable_query_rewriting
        )

        self.query_rewriter = QueryRewriter(
            self.llm
        )

        self.enable_relevance_filtering = (
            enable_relevance_filtering
        )

        self.relevance_filter = RelevanceFilter(
            threshold=relevance_threshold,
            score_field="rerank_score"
        )

        self.enable_citation_validation = (
            enable_citation_validation
        )

        self.citation_normalizer = CitationNormalizer()

        self.citation_validator = CitationValidator(
            require_citations=True
        )

        self.enable_grounding_validation = (
            enable_grounding_validation
        )

        self.grounding_validator = GroundingValidator(
            self.llm
        )

    def index_document(self, file_path):

        return self.retriever.index_document(
            file_path
        )

    def index_directory(self, directory):

        return self.retriever.index_directory(
            directory
        )

    def empty_response(
        self,
        query,
        retrieval_query,
        candidate_chunks=0,
        rejected_chunks=0
    ):

        answer = (
            self.citation_validator
            .INSUFFICIENT_RESPONSE
        )

        validation = (
            self.citation_validator.validate(
                answer,
                []
            )
        )

        return {
            "question": query,

            "rewritten_query": retrieval_query,

            "query_changed": (
                retrieval_query != query
            ),

            "query_rewriting_enabled": (
                self.enable_query_rewriting
            ),

            "relevance_filtering_enabled": (
                self.enable_relevance_filtering
            ),

            "relevance_threshold": (
                self.relevance_filter.get_threshold()
                if self.enable_relevance_filtering
                else None
            ),

            "candidate_chunks": candidate_chunks,

            "accepted_chunks": 0,

            "rejected_chunks": rejected_chunks,

            "acceptance_rate": 0.0,

            "answer": answer,

            "sources": [],

            "retrieved_chunks": 0,

            "invalid_citations": [],

            "citation_validation_enabled": (
                self.enable_citation_validation
            ),

            "citation_validation": validation,

            "grounding_validation_enabled": (
                self.enable_grounding_validation
            ),

            "grounding_validation": None,

            "grounding_validation_applied": False,

            "grounding_score": None,

            "answer_status": "insufficient_context"
        }

    def format_source(self, result):

        metadata = result["metadata"]

        return {
            "source_id": result["source_id"],

            "source": metadata.get("source"),

            "page": metadata.get("page"),

            "text": result["text"],

            "score": result["score"],

            "semantic_score": result.get(
                "semantic_score",
                result["score"]
                if self.retriever.retrieval_mode
                == "semantic"
                else None
            ),

            "keyword_score": result.get(
                "keyword_score",
                result["score"]
                if self.retriever.retrieval_mode
                == "keyword"
                else None
            ),

            "semantic_rank": result.get(
                "semantic_rank"
            ),

            "keyword_rank": result.get(
                "keyword_rank"
            ),

            "retrieval_mode": (
                self.retriever.retrieval_mode
            ),

            "retrieval_score": result.get(
                "retrieval_score",
                result["score"]
            ),

            "rerank_score": result.get(
                "rerank_score"
            ),

            "rerank_rank": result.get(
                "rerank_rank"
            ),

            "reranking_enabled": (
                self.retriever.enable_reranking
            ),

            "is_relevant": result.get(
                "is_relevant"
            ),

            "relevance_threshold": result.get(
                "relevance_threshold"
            )
        }

    def ask(self, query, top_k=3):

        if not isinstance(query, str):
            raise TypeError(
                "Query must be a string"
            )

        if not query.strip():
            raise ValueError(
                "Query cannot be empty"
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive"
            )

        if (
            self.enable_relevance_filtering
            and not self.retriever.enable_reranking
        ):
            raise ValueError(
                "Relevance filtering requires reranking"
            )

        if (
            self.enable_grounding_validation
            and not self.enable_citation_validation
        ):
            raise ValueError(
                "Grounding validation requires "
                "citation validation"
            )

        original_query = query

        retrieval_query = original_query

        # Empty index protection

        if self.get_total_chunks() == 0:
            return self.empty_response(
                original_query,
                retrieval_query
            )

        # Query rewriting

        if self.enable_query_rewriting:
            retrieval_query = (
                self.query_rewriter.rewrite(
                    original_query
                )
            )

        # Retrieval and reranking

        results = self.retriever.retrieve(
            retrieval_query,
            top_k=top_k,
            rerank_query=original_query
        )

        if not results:
            return self.empty_response(
                original_query,
                retrieval_query
            )

        candidate_chunks = len(results)

        rejected_chunks = 0

        acceptance_rate = 1.0

        # Relevance filtering

        if self.enable_relevance_filtering:

            filtered = (
                self.relevance_filter.filter_results(
                    results
                )
            )

            results = filtered["accepted"]

            rejected_chunks = (
                filtered["rejected_count"]
            )

            acceptance_rate = (
                filtered["acceptance_rate"]
            )

        if not results:
            return self.empty_response(
                original_query,
                retrieval_query,
                candidate_chunks=candidate_chunks,
                rejected_chunks=rejected_chunks
            )

        # Answer generation

        prompt = self.prompt_builder.build_prompt(
            original_query,
            results
        )

        generated_answer = self.llm.generate(
            prompt
        )

        # Normalize grouped citations before validation

        generated_answer = self.citation_normalizer.normalize(
            generated_answer
        )

        # Citation validation

        validation = (
            self.citation_validator.validate(
                generated_answer,
                results
            )
        )

        answer = generated_answer

        sources = []

        grounding = None

        grounding_applied = False

        if validation["is_abstention"]:

            answer_status = "insufficient_context"

        elif (
            self.enable_citation_validation
            and not validation["is_valid"]
        ):

            answer = self.CITATION_FAILURE_RESPONSE

            answer_status = (
                "citation_validation_failed"
            )

        elif validation["is_valid"]:

            resolved = (
                self.citation_validator.resolve_sources(
                    validation,
                    results
                )
            )

            sources = [
                self.format_source(result)
                for result in resolved
            ]

            answer_status = "citation_validated"

            # Claim-level grounding validation

            if self.enable_grounding_validation:

                grounding_applied = True

                grounding = (
                    self.grounding_validator.validate(
                        original_query,
                        generated_answer,
                        sources
                    )
                )

                if grounding["is_grounded"]:

                    answer_status = (
                        "grounding_validated"
                    )

                elif (
                    grounding["validation_status"]
                    == "failed"
                ):

                    answer = (
                        self.GROUNDING_ERROR_RESPONSE
                    )

                    sources = []

                    answer_status = (
                        "grounding_validation_error"
                    )

                else:

                    answer = (
                        self.GROUNDING_FAILURE_RESPONSE
                    )

                    sources = []

                    answer_status = (
                        "grounding_validation_failed"
                    )

        else:

            # Baseline mode

            for source_id in validation[
                "valid_citations"
            ]:

                result = results[
                    source_id - 1
                ].copy()

                result["source_id"] = source_id

                sources.append(
                    self.format_source(result)
                )

            answer_status = "unvalidated"

        return {
            "question": original_query,

            "rewritten_query": retrieval_query,

            "query_changed": (
                retrieval_query != original_query
            ),

            "query_rewriting_enabled": (
                self.enable_query_rewriting
            ),

            "relevance_filtering_enabled": (
                self.enable_relevance_filtering
            ),

            "relevance_threshold": (
                self.relevance_filter.get_threshold()
                if self.enable_relevance_filtering
                else None
            ),

            "candidate_chunks": candidate_chunks,

            "accepted_chunks": len(results),

            "rejected_chunks": rejected_chunks,

            "acceptance_rate": acceptance_rate,

            "answer": answer,

            "sources": sources,

            "retrieved_chunks": len(results),

            "invalid_citations": (
                validation["invalid_citations"]
            ),

            "citation_validation_enabled": (
                self.enable_citation_validation
            ),

            "citation_validation": validation,

            "grounding_validation_enabled": (
                self.enable_grounding_validation
            ),

            "grounding_validation": grounding,

            "grounding_validation_applied": (
                grounding_applied
            ),

            "grounding_score": (
                grounding["grounding_score"]
                if grounding is not None
                else None
            ),

            "answer_status": answer_status
        }

    # Save FAISS index and metadata

    def save_index(
        self,
        directory="data/vector_index"
    ):

        self.retriever.save_index(directory)

    # Load FAISS index and restore registries

    def load_index(
        self,
        directory="data/vector_index"
    ):

        self.retriever.load_index(directory)

    # Get total indexed chunks

    def get_total_chunks(self):

        return self.retriever.get_total_chunks()

    # Get latest document indexing result

    def get_last_indexing_result(self):

        return self.retriever.get_last_indexing_result()

    # Get duplicate detection statistics

    def get_duplicate_statistics(self):

        return self.retriever.get_duplicate_statistics()
