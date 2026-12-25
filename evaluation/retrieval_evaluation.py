
import argparse
import json
import math
import os
import time

from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import mean

import numpy as np
import pandas as pd
import psutil

from core.retriever import Retriever


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = Path(__file__).resolve().parent / "dataset.json"

TOP_K_VALUES = [1, 3, 5]

CONFIGURATIONS = {
    "semantic": {
        "mode": "semantic",
        "rerank": False
    },
    "hybrid": {
        "mode": "hybrid",
        "rerank": False
    },
    "reranked": {
        "mode": "hybrid",
        "rerank": True
    }
}

PROCESS = psutil.Process(os.getpid())


# ============================================================
# DATASET LOADING
# ============================================================

def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8-sig")
    )

    if not dataset["documents"]:
        raise ValueError("Dataset contains no documents")

    if not dataset["questions"]:
        raise ValueError("Dataset contains no questions")

    return dataset


# ============================================================
# MEMORY MONITORING
# ============================================================

def get_memory_mb():

    return PROCESS.memory_info().rss / (1024 ** 2)


# ============================================================
# EVALUATION INDEX
# ============================================================

def build_evaluation_index(documents):

    print("\nINITIALIZING EVALUATION RETRIEVER")

    memory_before = get_memory_mb()

    initialization_start = time.perf_counter()

    retriever = Retriever(
        chunk_size=150,
        overlap=30,
        chunking_method="smart",
        retrieval_mode="semantic",
        enable_reranking=False,
        enable_duplicate_detection=True
    )

    initialization_time = (
        time.perf_counter() - initialization_start
    )

    indexing_start = time.perf_counter()

    indexed_chunks = 0

    print("\nINDEXING EVALUATION DOCUMENTS")
    print("-" * 65)

    with TemporaryDirectory(
        prefix="deep_rag_evaluation_"
    ) as temp_dir:

        directory = Path(temp_dir)

        for document in documents:

            document_id = document["document_id"]

            file_path = directory / f"{document_id}.txt"

            file_path.write_text(
                document["text"],
                encoding="utf-8"
            )

            count = retriever.index_document(file_path)

            if count <= 0:
                raise RuntimeError(
                    f"Indexing failed for {document_id}"
                )

            indexed_chunks += count

            print(
                f"{document_id} | "
                f"{document['title']} | "
                f"{count} chunks"
            )

    indexing_time = (
        time.perf_counter() - indexing_start
    )

    assert retriever.get_total_chunks() == indexed_chunks

    memory_after = get_memory_mb()

    statistics = {
        "documents": len(documents),
        "chunks": indexed_chunks,
        "initialization_seconds": initialization_time,
        "indexing_seconds": indexing_time,
        "memory_before_mb": memory_before,
        "memory_after_mb": memory_after,
        "memory_change_mb": memory_after - memory_before
    }

    return retriever, statistics


# ============================================================
# SOURCE IDENTIFICATION
# ============================================================

def get_document_id(result):

    source = result["metadata"]["source"]

    return Path(source).stem


def normalize_text(text):

    return " ".join(text.split()).casefold()


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def calculate_metrics(results, question, top_k):

    relevant_ids = set(
        question["relevant_document_ids"]
    )

    if not relevant_ids:
        raise ValueError(
            "Ranking metrics require relevant documents"
        )

    results = results[:top_k]

    retrieved_ids = [
        get_document_id(result)
        for result in results
    ]

    seen_relevant = set()

    relevance = []

    for document_id in retrieved_ids:

        is_relevant = (
            document_id in relevant_ids
            and document_id not in seen_relevant
        )

        relevance.append(int(is_relevant))

        if is_relevant:
            seen_relevant.add(document_id)

    relevant_count = len(seen_relevant)

    # Precision@K uses K as the denominator.
    # Missing results count as non-relevant.

    precision = relevant_count / top_k

    recall = relevant_count / len(relevant_ids)

    hit_rate = float(relevant_count > 0)

    reciprocal_rank = 0.0

    for rank, label in enumerate(relevance, start=1):

        if label:
            reciprocal_rank = 1.0 / rank
            break

    dcg = sum(
        label / math.log2(rank + 1)
        for rank, label in enumerate(
            relevance,
            start=1
        )
    )

    ideal_hits = min(
        len(relevant_ids),
        top_k
    )

    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    ndcg = dcg / ideal_dcg if ideal_dcg else 0.0

    # Exact reference-evidence coverage.

    retrieved_texts = [
        normalize_text(result["text"])
        for result in results
    ]

    evidence = question["reference_evidence"]

    matched_evidence = sum(
        any(
            normalize_text(sentence) in text
            for text in retrieved_texts
        )
        for sentence in evidence
    )

    evidence_recall = (
        matched_evidence / len(evidence)
        if evidence else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "hit_rate": hit_rate,
        "mrr": reciprocal_rank,
        "ndcg": ndcg,
        "evidence_recall": evidence_recall,
        "complete_retrieval": float(
            seen_relevant == relevant_ids
        ),
        "retrieved_ids": retrieved_ids
    }


# ============================================================
# METRIC SELF-TESTS
# ============================================================

def verify_metrics():

    question = {
        "relevant_document_ids": [
            "DOC001",
            "DOC002"
        ],
        "reference_evidence": [
            "First evidence.",
            "Second evidence."
        ]
    }

    def result(document_id, text):

        return {
            "metadata": {
                "source": f"{document_id}.txt"
            },
            "text": text
        }

    results = [
        result("DOC001", "First evidence."),
        result("DOC003", "Unrelated evidence."),
        result("DOC002", "Second evidence.")
    ]

    metrics = calculate_metrics(
        results,
        question,
        top_k=3
    )

    assert math.isclose(
        metrics["precision"],
        2 / 3
    )

    assert metrics["recall"] == 1.0
    assert metrics["hit_rate"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["evidence_recall"] == 1.0
    assert metrics["complete_retrieval"] == 1.0

    assert math.isclose(
        metrics["ndcg"],
        1.5 / (1 + 1 / math.log2(3))
    )

    empty = calculate_metrics(
        [],
        question,
        top_k=3
    )

    assert empty["precision"] == 0.0
    assert empty["recall"] == 0.0
    assert empty["mrr"] == 0.0
    assert empty["ndcg"] == 0.0

    duplicates = calculate_metrics(
        [
            result("DOC001", "First evidence."),
            result("DOC001", "First evidence.")
        ],
        question,
        top_k=2
    )

    assert duplicates["precision"] == 0.5
    assert duplicates["recall"] == 0.5

    delayed = calculate_metrics(
        [
            result("DOC003", "Unrelated."),
            result("DOC001", "First evidence.")
        ],
        question,
        top_k=2
    )

    assert delayed["mrr"] == 0.5

    print("METRIC SELF-TESTS PASSED")


# ============================================================
# RETRIEVAL EVALUATION
# ============================================================

def evaluate_retrieval(
    retriever,
    questions,
    configuration="semantic",
    top_k_values=None
):

    if top_k_values is None:
        top_k_values = TOP_K_VALUES

    config = CONFIGURATIONS[configuration]

    answerable = [
        question
        for question in questions
        if question["answerable"]
    ]

    unanswerable = [
        question
        for question in questions
        if not question["answerable"]
    ]

    if not answerable:
        raise ValueError(
            "No answerable evaluation questions"
        )

    print("\n" + "=" * 70)
    print(f"CONFIGURATION: {configuration.upper()}")
    print("=" * 70)

    print("Answerable questions:", len(answerable))
    print("Unanswerable questions:", len(unanswerable))

    # Warm up the retrieval model.
    # Excluded from measured query latency.

    retriever.retrieve(
        answerable[0]["question"],
        top_k=max(top_k_values),
        mode=config["mode"],
        rerank=config["rerank"]
    )

    records = []
    summaries = []

    for top_k in top_k_values:

        print(f"\nEVALUATING TOP K = {top_k}")
        print("-" * 65)

        current_records = []

        for question in answerable:

            start = time.perf_counter()

            results = retriever.retrieve(
                question["question"],
                top_k=top_k,
                mode=config["mode"],
                rerank=config["rerank"]
            )

            latency_ms = (
                time.perf_counter() - start
            ) * 1000

            metrics = calculate_metrics(
                results,
                question,
                top_k
            )

            record = {
                "configuration": configuration,
                "question_id": question["question_id"],
                "question_type": question["question_type"],
                "split": question["split"],
                "top_k": top_k,
                "expected_ids": (
                    question["relevant_document_ids"]
                ),
                "latency_ms": latency_ms,
                **metrics
            }

            current_records.append(record)
            records.append(record)

            print(
                f"{question['question_id']} | "
                f"Recall: {metrics['recall']:.2f} | "
                f"MRR: {metrics['mrr']:.2f} | "
                f"{latency_ms:.2f} ms"
            )

        summary = {
            "configuration": configuration,
            "top_k": top_k,
            "questions": len(current_records)
        }

        metric_names = [
            "precision",
            "recall",
            "hit_rate",
            "mrr",
            "ndcg",
            "evidence_recall",
            "complete_retrieval"
        ]

        for metric in metric_names:

            summary[metric] = mean(
                record[metric]
                for record in current_records
            )

        latencies = [
            record["latency_ms"]
            for record in current_records
        ]

        summary["mean_latency_ms"] = mean(latencies)

        summary["p95_latency_ms"] = float(
            np.percentile(latencies, 95)
        )

        summaries.append(summary)

    return summaries, records


# ============================================================
# REPORTING
# ============================================================

def print_index_statistics(statistics):

    print("\n" + "=" * 70)
    print("EVALUATION INDEX STATISTICS")
    print("=" * 70)

    for key, value in statistics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")


def print_results(summaries):

    dataframe = pd.DataFrame(summaries)

    print("\n" + "=" * 100)
    print("RETRIEVAL PERFORMANCE SUMMARY")
    print("=" * 100)

    columns = [
        "configuration",
        "top_k",
        "questions",
        "precision",
        "recall",
        "hit_rate",
        "mrr",
        "ndcg",
        "evidence_recall",
        "complete_retrieval"
    ]

    print(
        dataframe[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nRETRIEVAL LATENCY")

    print(
        dataframe[
            [
                "configuration",
                "top_k",
                "mean_latency_ms",
                "p95_latency_ms"
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.2f}"
        )
    )


def print_missed_questions(records):

    misses = [
        record
        for record in records
        if record["recall"] < 1.0
    ]

    print("\nINCOMPLETE DOCUMENT RETRIEVAL")
    print("-" * 65)

    if not misses:
        print("No incomplete retrieval cases.")
        return

    for record in misses:

        print(
            f"{record['configuration']} | "
            f"K={record['top_k']} | "
            f"{record['question_id']} | "
            f"Expected: {record['expected_ids']} | "
            f"Retrieved: {record['retrieved_ids']}"
        )


# ============================================================
# MAIN EXECUTION
# ============================================================


# ============================================================
# RELEVANCE THRESHOLD CALIBRATION
# ============================================================

def calibrate_relevance(retriever, questions):

    from core.relevance_filter import RelevanceFilter

    if not questions:
        raise ValueError("No calibration questions")

    if any(q["split"] != "calibration" for q in questions):
        raise ValueError("Threshold selection requires calibration data")

    candidate_k = retriever.get_total_chunks()

    print("\n" + "=" * 70)
    print("RELEVANCE THRESHOLD CALIBRATION")
    print("=" * 70)

    print("Questions:", len(questions))
    print("Candidates per question:", candidate_k)

    scored_questions = []
    all_scores = []

    scoring_start = time.perf_counter()

    for question in questions:

        results = retriever.retrieve(
            question["question"],
            top_k=candidate_k,
            mode="hybrid",
            rerank=True
        )

        relevant_ids = set(
            question["relevant_document_ids"]
        )

        for result in results:

            score = float(result["rerank_score"])

            if not math.isfinite(score):
                raise ValueError("Non-finite reranking score")

            all_scores.append(score)

        scored_questions.append({
            "question": question,
            "results": results,
            "relevant_ids": relevant_ids
        })

        print(
            f"{question['question_id']} | "
            f"Answerable: {question['answerable']} | "
            f"Scored passages: {len(results)}"
        )

    scoring_seconds = time.perf_counter() - scoring_start

    if not all_scores:
        raise RuntimeError("No relevance scores generated")

    thresholds = sorted(
        set(
            [float(value) for value in range(-15, 16)]
            + all_scores
            + [math.nextafter(max(all_scores), math.inf)]
        )
    )

    def safe_divide(numerator, denominator):

        return (
            numerator / denominator
            if denominator else 0.0
        )

    def evaluate_threshold(threshold):

        relevance_filter = RelevanceFilter(
            threshold=threshold
        )

        tp = fp = tn = fn = 0

        answerable_count = 0
        unanswerable_count = 0

        rejected_unanswerable = 0
        rejected_answerable = 0

        evidence_recalls = []
        document_recalls = []
        complete_retrieval = []

        for item in scored_questions:

            question = item["question"]
            results = item["results"]
            relevant_ids = item["relevant_ids"]

            filtered = relevance_filter.filter_results(
                results
            )

            accepted = filtered["accepted"]
            rejected = filtered["rejected"]

            for result in accepted:

                if get_document_id(result) in relevant_ids:
                    tp += 1
                else:
                    fp += 1

            for result in rejected:

                if get_document_id(result) in relevant_ids:
                    fn += 1
                else:
                    tn += 1

            # Measure filtering under the current K=3 policy.

            top_results = results[:3]

            top_filtered = relevance_filter.filter_results(
                top_results
            )

            top_accepted = top_filtered["accepted"]

            if question["answerable"]:

                answerable_count += 1

                if not top_accepted:
                    rejected_answerable += 1

                metrics = calculate_metrics(
                    top_accepted,
                    question,
                    top_k=3
                )

                document_recalls.append(
                    metrics["recall"]
                )

                complete_retrieval.append(
                    metrics["complete_retrieval"]
                )

                # Count evidence only from relevant documents.

                accepted_texts = [
                    normalize_text(result["text"])
                    for result in top_accepted
                    if get_document_id(result) in relevant_ids
                ]

                evidence = question["reference_evidence"]

                matched = sum(
                    any(
                        normalize_text(sentence) in text
                        for text in accepted_texts
                    )
                    for sentence in evidence
                )

                evidence_recalls.append(
                    safe_divide(matched, len(evidence))
                )

            else:

                unanswerable_count += 1

                if not top_accepted:
                    rejected_unanswerable += 1

        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)

        f1 = safe_divide(
            2 * precision * recall,
            precision + recall
        )

        accuracy = safe_divide(
            tp + tn,
            tp + fp + tn + fn
        )

        return {
            "threshold": threshold,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "accuracy": accuracy,
            "false_rejection_rate": safe_divide(
                fn, tp + fn
            ),
            "unanswerable_rejection": safe_divide(
                rejected_unanswerable,
                unanswerable_count
            ),
            "answerable_rejection": safe_divide(
                rejected_answerable,
                answerable_count
            ),
            "document_recall_at_3": (
                mean(document_recalls)
                if document_recalls else 0.0
            ),
            "evidence_recall_at_3": (
                mean(evidence_recalls)
                if evidence_recalls else 0.0
            ),
            "complete_retrieval_at_3": (
                mean(complete_retrieval)
                if complete_retrieval else 0.0
            )
        }

    evaluations = [
        evaluate_threshold(threshold)
        for threshold in thresholds
    ]

    ranked = sorted(
        evaluations,
        key=lambda item: (
            item["f1"],
            item["recall"],
            item["evidence_recall_at_3"],
            item["unanswerable_rejection"]
        ),
        reverse=True
    )

    best = ranked[0]

    print("\n" + "=" * 70)
    print("SCORE DISTRIBUTION")
    print("=" * 70)

    relevant_scores = []
    irrelevant_scores = []

    for item in scored_questions:

        for result in item["results"]:

            score = float(result["rerank_score"])

            if get_document_id(result) in item["relevant_ids"]:
                relevant_scores.append(score)
            else:
                irrelevant_scores.append(score)

    for label, scores in [
        ("Relevant", relevant_scores),
        ("Irrelevant", irrelevant_scores)
    ]:

        if scores:

            print(
                f"{label} | "
                f"Count: {len(scores)} | "
                f"Min: {min(scores):.4f} | "
                f"Max: {max(scores):.4f} | "
                f"Mean: {mean(scores):.4f}"
            )

    print("\n" + "=" * 100)
    print("TOP 10 CALIBRATION THRESHOLDS")
    print("=" * 100)

    columns = [
        "threshold",
        "precision",
        "recall",
        "f1",
        "accuracy",
        "unanswerable_rejection",
        "evidence_recall_at_3"
    ]

    dataframe = pd.DataFrame(ranked[:10])

    print(
        dataframe[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\n" + "=" * 70)
    print("SELECTED CALIBRATION THRESHOLD")
    print("=" * 70)

    for key, value in best.items():

        if isinstance(value, float):
            print(f"{key}: {value:.8f}")
        else:
            print(f"{key}: {value}")

    print("\nTHRESHOLD COMPARISON")

    comparison = pd.DataFrame([
        evaluate_threshold(
            math.nextafter(min(all_scores), -math.inf)
        ),
        evaluate_threshold(0.0),
        best
    ])

    comparison.insert(
        0,
        "configuration",
        ["No filtering", "Threshold 0", "Calibrated"]
    )

    print(
        comparison[
            ["configuration"] + columns
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\n" + "=" * 70)
    print("QUESTION-LEVEL FILTERING RESULTS")
    print("=" * 70)

    relevance_filter = RelevanceFilter(
        threshold=best["threshold"]
    )

    for item in scored_questions:

        question = item["question"]

        filtered = relevance_filter.filter_results(
            item["results"][:3]
        )

        accepted_ids = [
            get_document_id(result)
            for result in filtered["accepted"]
        ]

        print(
            f"{question['question_id']} | "
            f"Answerable: {question['answerable']} | "
            f"Expected: {question['relevant_document_ids']} | "
            f"Accepted: {accepted_ids}"
        )

    print("\n" + "=" * 70)
    print("FINAL CALIBRATION STATUS")
    print("=" * 70)

    print("Calibration questions:", len(questions))
    print("Scored query-passage pairs:", len(all_scores))
    print("Thresholds evaluated:", len(thresholds))
    print("Scoring time seconds:", round(scoring_seconds, 4))
    print("Final process memory MB:", round(get_memory_mb(), 2))
    print("Held-out test questions evaluated: 0")
    print("Gemini API calls: 0")
    print("Production index modified: No")
    print("Production threshold modified: No")

    print("\nRELEVANCE CALIBRATION COMPLETED SUCCESSFULLY")

    return best


def main():

    parser = argparse.ArgumentParser(
        description="Deep RAG Engine Retrieval Evaluation"
    )

    parser.add_argument(
        "--configuration",
        choices=[
            "semantic",
            "hybrid",
            "reranked",
            "all"
        ],
        default="semantic"
    )

    parser.add_argument(
        "--split",
        choices=["calibration", "test"],
        default="calibration"
    )

    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Calibrate the relevance threshold"
    )

    args = parser.parse_args()

    if args.calibrate and args.split != "calibration":
        parser.error(
            "Calibration must use the calibration split"
        )

    print("=" * 70)
    print("DEEP RAG ENGINE - RETRIEVAL EVALUATION")
    print("=" * 70)

    verify_metrics()

    dataset = load_dataset()

    questions = [
        question
        for question in dataset["questions"]
        if question["split"] == args.split
    ]

    print("\nDataset:", dataset["dataset_name"])
    print("Version:", dataset["version"])
    print("Selected split:", args.split)
    print("Selected questions:", len(questions))
    print("Top K values:", TOP_K_VALUES)

    retriever, index_statistics = (
        build_evaluation_index(
            dataset["documents"]
        )
    )

    print_index_statistics(index_statistics)

    if args.calibrate:
        calibrate_relevance(retriever, questions)
        return

    if args.configuration == "all":

        configurations = list(
            CONFIGURATIONS.keys()
        )

    else:

        configurations = [
            args.configuration
        ]

    all_summaries = []
    all_records = []

    for configuration in configurations:

        summaries, records = evaluate_retrieval(
            retriever,
            questions,
            configuration=configuration
        )

        all_summaries.extend(summaries)
        all_records.extend(records)

    print_results(all_summaries)

    print_missed_questions(all_records)

    print("\n" + "=" * 70)
    print("FINAL EVALUATION STATUS")
    print("=" * 70)

    print("Evaluation split:", args.split)
    print("Configurations:", configurations)
    print("Measured retrieval calls:", len(all_records))
    print("Final process memory MB:", round(get_memory_mb(), 2))
    print("Gemini API calls: 0")
    print("Production index modified: No")
    print("Persistent evaluation index created: No")

    print(
        "Unanswerable questions excluded from "
        "standard ranking metrics."
    )

    print("\nRETRIEVAL EVALUATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":

    main()
