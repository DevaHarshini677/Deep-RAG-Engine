import argparse
import json
import hashlib
import threading
from functools import wraps
from google.genai.models import Models
import math
import os
import time

from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import mean
from unittest.mock import patch

import instructor
import pandas as pd

from dotenv import load_dotenv
from openai import OpenAI

from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)

from core.rag_pipeline import RAGPipeline

from evaluation.retrieval_evaluation import (
    load_dataset,
    get_memory_mb
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TOP_K = 3

CALIBRATED_THRESHOLD = -2.0

METRIC_NAMES = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall"
]


# ============================================================
# RAGAS INITIALIZATION
# ============================================================


class EvaluationRateLimiter:

    def __init__(self, interval=6.1):

        self.interval = interval
        self.next_request = 0.0
        self.request_count = 0
        self.wait_seconds = 0.0
        self.lock = threading.Lock()

    def wait(self):

        with self.lock:

            delay = max(
                0.0,
                self.next_request - time.monotonic()
            )

            if delay > 0:

                print(
                    f"  API throttle: waiting {delay:.1f}s",
                    flush=True
                )

                time.sleep(delay)

                self.wait_seconds += delay

            self.next_request = (
                time.monotonic() + self.interval
            )

            self.request_count += 1

    def cooldown(self, seconds=65.0):

        with self.lock:

            self.next_request = max(
                self.next_request,
                time.monotonic() + seconds
            )


RATE_LIMITER = EvaluationRateLimiter()


def is_rate_limit_error(error):

    return (
        getattr(error, "status_code", None) == 429
        or getattr(error, "code", None) == 429
        or type(error).__name__ == "RateLimitError"
    )


def rate_limited(method):

    @wraps(method)
    def wrapped(*args, **kwargs):

        RATE_LIMITER.wait()

        try:

            return method(*args, **kwargs)

        except Exception as error:

            if is_rate_limit_error(error):

                RATE_LIMITER.cooldown(65.0)

                print(
                    "  Rate limit detected. "
                    "65-second cooldown scheduled.",
                    flush=True
                )

            raise

    return wrapped


def install_rate_limiters():

    Models.generate_content = rate_limited(
        Models.generate_content
    )

    OpenAI.request = rate_limited(
        OpenAI.request
    )


def save_checkpoint(path, identity, records):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    payload = {
        "identity": identity,
        "records": records
    }

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    os.replace(temporary, path)


def load_checkpoint(path, identity):

    if not path.exists():

        raise FileNotFoundError(
            "No checkpoint available to resume"
        )

    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    if payload["identity"] != identity:

        raise RuntimeError(
            "Checkpoint configuration mismatch"
        )

    return payload["records"]


def initialize_metrics():

    load_dotenv(
        dotenv_path=BASE_DIR / ".env"
    )

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "Gemini API key is missing"
        )

    model_name = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    )

    client = OpenAI(
        api_key=api_key,
        base_url=(
            "https://generativelanguage.googleapis.com/"
            "v1beta/openai/"
        ),
        max_retries=0,
        timeout=60.0
    )

    evaluator = llm_factory(
        model_name,
        provider="openai",
        client=client,
        adapter="instructor",
        mode=instructor.Mode.JSON
    )

    embeddings = HuggingFaceEmbeddings(
        model=(
            "sentence-transformers/"
            "all-MiniLM-L6-v2"
        ),
        use_api=False,
        device="cpu",
        normalize_embeddings=True
    )

    metrics = {
        "faithfulness": Faithfulness(
            llm=evaluator
        ),

        "answer_relevancy": AnswerRelevancy(
            llm=evaluator,
            embeddings=embeddings
        ),

        "context_precision": ContextPrecision(
            llm=evaluator
        ),

        "context_recall": ContextRecall(
            llm=evaluator
        )
    }

    print("Evaluator model:", model_name)
    print("Evaluation embeddings: Local CPU")
    print("RAGAS metrics initialized:", len(metrics))

    return metrics


# ============================================================
# TEMPORARY EVALUATION PIPELINE
# ============================================================

def build_pipeline(documents, configuration):

    filtering_enabled = (
        configuration == "filtered"
    )

    pipeline = RAGPipeline(
        chunk_size=150,
        overlap=30,
        retrieval_mode="hybrid",
        enable_reranking=True,
        enable_query_rewriting=True,
        enable_relevance_filtering=filtering_enabled,
        relevance_threshold=CALIBRATED_THRESHOLD,
        enable_citation_validation=True,
        enable_grounding_validation=True
    )

    print("\nINDEXING EVALUATION DOCUMENTS")
    print("-" * 60)

    with TemporaryDirectory() as directory:

        directory = Path(directory)

        for document in documents:

            file_path = directory / (
                document["document_id"] + ".txt"
            )

            file_path.write_text(
                document["text"],
                encoding="utf-8"
            )

            count = pipeline.index_document(
                str(file_path)
            )

            if count <= 0:
                raise RuntimeError(
                    "Document indexing failed: "
                    + document["document_id"]
                )

            print(
                document["document_id"],
                "| Chunks:",
                count
            )

    print(
        "Total evaluation chunks:",
        pipeline.get_total_chunks()
    )

    return pipeline


# ============================================================
# ACTUAL CONTEXT CAPTURE
# ============================================================

def generate_evaluation_record(
    pipeline,
    question
):

    captured_contexts = []
    captured_document_ids = []

    original_build_prompt = (
        pipeline.prompt_builder.build_prompt
    )

    def capture_prompt(query, results):

        captured_contexts.extend(
            result["text"]
            for result in results
        )

        captured_document_ids.extend(
            Path(
                result["metadata"]["source"]
            ).stem
            for result in results
        )

        return original_build_prompt(
            query,
            results
        )

    start = time.perf_counter()

    with patch.object(
        pipeline.prompt_builder,
        "build_prompt",
        side_effect=capture_prompt
    ):

        result = pipeline.ask(
            question["question"],
            top_k=TOP_K
        )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    citation = (
        result.get("citation_validation")
        or {}
    )

    grounding = (
        result.get("grounding_validation")
        or {}
    )

    status = result["answer_status"]

    is_abstention = (
        status == "insufficient_context"
    )

    is_validated_answer = (
        status == "grounding_validated"
    )

    return {
        "question_id": question["question_id"],

        "question_type": question["question_type"],

        "answerable": question["answerable"],

        "user_input": question["question"],

        "rewritten_query": result.get(
            "rewritten_query"
        ),

        "reference": question["reference_answer"],

        "response": result["answer"],

        "retrieved_contexts": captured_contexts,

        "retrieved_document_ids": (
            captured_document_ids
        ),

        "expected_document_ids": (
            question["relevant_document_ids"]
        ),

        "answer_status": status,

        "is_abstention": is_abstention,

        "is_validated_answer": (
            is_validated_answer
        ),

        "context_count": len(
            captured_contexts
        ),

        "candidate_chunks": result.get(
            "candidate_chunks", 0
        ),

        "accepted_chunks": result.get(
            "accepted_chunks", 0
        ),

        "rejected_chunks": result.get(
            "rejected_chunks", 0
        ),

        "citation_validity": citation.get(
            "citation_validity_rate"
        ),

        "citation_is_valid": citation.get(
            "is_valid"
        ),

        "grounding_score": result.get(
            "grounding_score"
        ),

        "total_claims": grounding.get(
            "total_claims", 0
        ),

        "supported_claims": grounding.get(
            "supported_claims", 0
        ),

        "unsupported_claims": grounding.get(
            "unsupported_claims", 0
        ),

        "contradicted_claims": grounding.get(
            "contradicted_claims", 0
        ),

        "response_latency_ms": latency_ms,

        "faithfulness": None,

        "answer_relevancy": None,

        "context_precision": None,

        "context_recall": None,

        "metric_errors": {}
    }


# ============================================================
# RAGAS METRIC EXECUTION
# ============================================================

def evaluate_record(record, metrics):

    if not record["answerable"]:
        return record

    question = record["user_input"]

    response = record["response"]

    reference = record["reference"]

    contexts = record["retrieved_contexts"]

    metric_arguments = {}

    # Context metrics do not require a generated answer.

    if contexts:

        metric_arguments["context_precision"] = {
            "user_input": question,
            "reference": reference,
            "retrieved_contexts": contexts
        }

        metric_arguments["context_recall"] = {
            "user_input": question,
            "reference": reference,
            "retrieved_contexts": contexts
        }

    else:

        # No context means no reference evidence
        # was retrieved for an answerable question.

        record["context_recall"] = 0.0

    # Evaluate only answers actually released
    # after successful grounding validation.

    if record["is_validated_answer"]:

        metric_arguments["answer_relevancy"] = {
            "user_input": question,
            "response": response
        }

        if contexts:

            metric_arguments["faithfulness"] = {
                "user_input": question,
                "response": response,
                "retrieved_contexts": contexts
            }

    for name, arguments in metric_arguments.items():

        try:

            result = metrics[name].score(
                **arguments
            )

            value = float(result.value)

            if not math.isfinite(value):
                raise ValueError(
                    "Non-finite metric score"
                )

            record[name] = value

            print(
                f"  {name}: {value:.4f}"
            )

        except Exception as error:

            record["metric_errors"][name] = (
                type(error).__name__
            )

            print(
                f"  {name}: FAILED "
                f"({type(error).__name__})"
            )

            break

    return record


# ============================================================
# SUMMARY UTILITIES
# ============================================================

def safe_mean(values):

    valid = [
        value
        for value in values
        if value is not None
    ]

    return mean(valid) if valid else None


def format_value(value):

    if value is None:
        return "N/A"

    return f"{value:.4f}"


def print_summary(records):

    print("\n" + "=" * 70)
    print("RAGAS EVALUATION SUMMARY")
    print("=" * 70)

    columns = [
        "question_id",
        "answerable",
        "answer_status",
        "context_count",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall"
    ]

    dataframe = pd.DataFrame(records)

    print(
        dataframe[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
            na_rep="N/A"
        )
    )

    print("\nAGGREGATE METRICS")
    print("-" * 60)

    answerable = [
        record for record in records
        if record["answerable"]
    ]

    unanswerable = [
        record for record in records
        if not record["answerable"]
    ]

    for name in METRIC_NAMES:

        values = [
            record[name]
            for record in answerable
        ]

        available = sum(
            value is not None
            for value in values
        )

        print(
            f"{name}: "
            f"{format_value(safe_mean(values))} "
            f"| Coverage: "
            f"{available}/{len(answerable)}"
        )

    print("\nANSWER AND ABSTENTION ANALYSIS")
    print("-" * 60)

    validated = sum(
        record["is_validated_answer"]
        for record in answerable
    )

    correct_abstentions = sum(
        record["is_abstention"]
        for record in unanswerable
    )

    false_abstentions = sum(
        record["is_abstention"]
        for record in answerable
    )

    print("Total questions:", len(records))
    print("Answerable:", len(answerable))
    print("Unanswerable:", len(unanswerable))

    print(
        "Grounding-validated answerable responses:",
        validated
    )

    print(
        "Answerable abstentions:",
        false_abstentions
    )

    print(
        "Correct unanswerable abstentions:",
        correct_abstentions
    )

    if unanswerable:

        print(
            "Unanswerable abstention rate:",
            f"{correct_abstentions / len(unanswerable):.4f}"
        )

    print("\nCITATION AND GROUNDING SUMMARY")
    print("-" * 60)

    print(
        "Mean citation validity:",
        format_value(
            safe_mean([
                record["citation_validity"]
                for record in records
            ])
        )
    )

    print(
        "Mean grounding score:",
        format_value(
            safe_mean([
                record["grounding_score"]
                for record in records
            ])
        )
    )

    for field in [
        "total_claims",
        "supported_claims",
        "unsupported_claims",
        "contradicted_claims"
    ]:

        print(
            field + ":",
            sum(
                record[field]
                for record in records
            )
        )

    print("\nRESPONSE PERFORMANCE")
    print("-" * 60)

    print(
        "Mean response latency (ms):",
        round(
            mean([
                record["response_latency_ms"]
                for record in records
            ]),
            2
        )
    )

    print(
        "Mean context count:",
        round(
            mean([
                record["context_count"]
                for record in records
            ]),
            4
        )
    )

    errors = sum(
        len(record["metric_errors"])
        for record in records
    )

    print("Metric execution errors:", errors)

    return errors


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Deep RAG Engine RAGAS Evaluation"
    )

    parser.add_argument(
        "--split",
        choices=["calibration", "test"],
        default="calibration"
    )

    parser.add_argument(
        "--configuration",
        choices=["production", "filtered"],
        default="production"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=1
    )

    parser.add_argument(
        "--skip-ragas",
        action="store_true",
        help="Evaluate pipeline without RAGAS scoring"
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from a matching checkpoint"
    )

    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be positive")

    load_dotenv(
        dotenv_path=BASE_DIR / ".env"
    )

    dataset = load_dataset()

    questions = [
        question
        for question in dataset["questions"]
        if question["split"] == args.split
    ][:args.limit]

    if not questions:
        raise RuntimeError(
            "No evaluation questions selected"
        )

    print("=" * 70)
    print("DEEP RAG ENGINE - RAG EVALUATION")
    print("=" * 70)

    print("Dataset version:", dataset["version"])
    print("Split:", args.split)
    print("Configuration:", args.configuration)
    print("Questions selected:", len(questions))
    print("Top K:", TOP_K)
    print("RAGAS enabled:", not args.skip_ragas)

    start = time.perf_counter()

    pipeline = build_pipeline(
        dataset["documents"],
        args.configuration
    )

    metrics = (
        {}
        if args.skip_ragas
        else initialize_metrics()
    )

    identity = {
        "dataset_version": dataset["version"],
        "dataset_hash": hashlib.sha256(
            json.dumps(
                dataset,
                sort_keys=True
            ).encode("utf-8")
        ).hexdigest(),
        "split": args.split,
        "configuration": args.configuration,
        "limit": args.limit,
        "ragas_enabled": not args.skip_ragas,
        "top_k": TOP_K,
        "threshold": CALIBRATED_THRESHOLD,
        "model": os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        )
    }

    mode = (
        "pipeline"
        if args.skip_ragas
        else "ragas"
    )

    checkpoint_path = (
        BASE_DIR
        / "evaluation"
        / "results"
        / (
            f"{args.split}_"
            f"{args.configuration}_"
            f"{mode}_"
            f"{args.limit}.json"
        )
    )

    if args.resume:

        records = load_checkpoint(
            checkpoint_path,
            identity
        )

    else:

        if checkpoint_path.exists():

            raise RuntimeError(
                "Checkpoint already exists. "
                "Use --resume to continue."
            )

        records = []

        save_checkpoint(
            checkpoint_path,
            identity,
            records
        )

    completed_ids = {
        record["question_id"]
        for record in records
    }

    print("Checkpoint:", checkpoint_path)
    print("Previously completed:", len(records))

    print("API request interval: 6.1 seconds")

    install_rate_limiters()

    for question in questions:

        if question["question_id"] in completed_ids:

            print(
                "Skipping completed:",
                question["question_id"]
            )

            continue

        print("\n" + "=" * 70)

        print(
            question["question_id"],
            "|",
            question["question"]
        )

        try:

            record = generate_evaluation_record(
                pipeline,
                question
            )

        except Exception as error:

            print(
                "Pipeline evaluation interrupted:",
                type(error).__name__
            )

            print("Completed records:", len(records))
            print("Resume using --resume")

            raise SystemExit(1)

        if record["answer_status"] == "grounding_validation_error":

            print("Grounding evaluation error.")
            print("Question not marked complete.")
            print("Resume using --resume")

            raise SystemExit(1)

        print("Answer:", record["response"])
        print("Reference:", record["reference"])

        print(
            "Answer status:",
            record["answer_status"]
        )

        print(
            "Captured contexts:",
            record["context_count"]
        )

        print(
            "Retrieved documents:",
            record["retrieved_document_ids"]
        )

        print(
            "Expected documents:",
            record["expected_document_ids"]
        )

        print(
            "Response latency (ms):",
            round(
                record["response_latency_ms"],
                2
            )
        )

        if not args.skip_ragas:

            print("\nRAGAS METRIC SCORES")

            record = evaluate_record(
                record,
                metrics
            )

        if record["metric_errors"]:

            print(
                "Metric evaluation interrupted:",
                record["metric_errors"]
            )

            print("Question not marked complete.")
            print("Completed records:", len(records))
            print("Resume using --resume")

            raise SystemExit(1)

        records.append(record)

        save_checkpoint(
            checkpoint_path,
            identity,
            records
        )

        print(
            f"Checkpoint saved: "
            f"{len(records)}/{len(questions)}"
        )

    errors = print_summary(records)

    print("\n" + "=" * 70)
    print("FINAL EVALUATION STATUS")
    print("=" * 70)

    print(
        "Total execution seconds:",
        round(
            time.perf_counter() - start,
            2
        )
    )

    print(
        "Final process memory MB:",
        round(get_memory_mb(), 2)
    )

    print(
        "Throttled API calls:",
        RATE_LIMITER.request_count
    )

    print(
        "Throttle waiting seconds:",
        round(RATE_LIMITER.wait_seconds, 2)
    )

    print("Checkpoint saved:", checkpoint_path)

    print("Production index modified: No")
    print("Production configuration modified: No")
    print("Persistent evaluation index created: No")

    if errors:

        print(
            "\nEVALUATION COMPLETED "
            "WITH METRIC ERRORS"
        )

        raise SystemExit(1)

    print(
        "\nRAG EVALUATION EXECUTION "
        "COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()