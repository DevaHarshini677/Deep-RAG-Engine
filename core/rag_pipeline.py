
import re

from core.retriever import Retriever
from core.llm import GeminiLLM
from core.prompt_builder import PromptBuilder


class RAGPipeline:

    def __init__(self, chunk_size=150, overlap=30):

        self.retriever = Retriever(
            chunk_size=chunk_size,
            overlap=overlap
        )

        self.llm = GeminiLLM()

        self.prompt_builder = PromptBuilder()

    def index_document(self, file_path):

        return self.retriever.index_document(
            file_path
        )

    def index_directory(self, directory):

        return self.retriever.index_directory(
            directory
        )

    def ask(self, query, top_k=3):

        if not query.strip():
            raise ValueError(
                "Query cannot be empty"
            )

        # Retrieve relevant document chunks
        results = self.retriever.retrieve(
            query,
            top_k=top_k
        )

        # Handle empty retrieval results
        if not results:

            return {
                "question": query,
                "answer": (
                    "The provided documents do not "
                    "contain sufficient information "
                    "to answer this question."
                ),
                "sources": [],
                "retrieved_chunks": 0,
                "invalid_citations": []
            }

        # Build document-grounded prompt
        prompt = self.prompt_builder.build_prompt(
            query,
            results
        )

        # Generate answer using Gemini
        answer = self.llm.generate(prompt)

        # Extract cited source identifiers
        cited_ids = list(dict.fromkeys(
            int(number)
            for number in re.findall(
                r"\[Source\s+(\d+)\]",
                answer,
                flags=re.IGNORECASE
            )
        ))

        sources = []
        invalid_citations = []

        for source_id in cited_ids:

            if not 1 <= source_id <= len(results):

                invalid_citations.append(source_id)
                continue

            result = results[source_id - 1]

            metadata = result["metadata"]

            sources.append({
                "source_id": source_id,
                "source": metadata.get("source"),
                "page": metadata.get("page"),
                "text": result["text"],
                "score": result["score"]
            })

        return {
            "question": query,
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": len(results),
            "invalid_citations": invalid_citations
        }

    def save_index(self, directory="data/vector_index"):

        self.retriever.save_index(directory)

    def load_index(self, directory="data/vector_index"):

        self.retriever.load_index(directory)

    def get_total_chunks(self):

        return self.retriever.get_total_chunks()
