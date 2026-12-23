
from pathlib import Path
from tempfile import TemporaryDirectory

from core.retriever import Retriever


print("=" * 70)
print("DEEP RAG ENGINE - RELEVANCE CALIBRATION")
print("=" * 70)


# Initialize local retrieval engine

retriever = Retriever(
    chunk_size=150,
    overlap=30,
    retrieval_mode="hybrid",
    enable_reranking=True
)


# Synthetic evaluation documents

documents = {

    "placement.txt": (
        "AI-Powered Career Placement Prediction System. "
        "Technologies include React.js, Flask, Python, "
        "REST APIs and Tailwind CSS. "
        "The application collects student academic "
        "and technical details to predict placement outcomes. "
        "The frontend is deployed on Netlify."
    ),

    "deepfake.txt": (
        "Deepfake Detection Using MobileNetV2 and LSTM. "
        "The system classifies deepfake videos using "
        "spatial feature extraction and temporal analysis. "
        "Python, TensorFlow, Keras and OpenCV are used. "
        "Video preprocessing includes frame extraction, "
        "face detection and normalization."
    ),

    "employee.txt": (
        "Employee Management System. "
        "A relational database developed using MySQL "
        "and SQL. The database contains five tables "
        "for employees, departments, salaries, "
        "projects and assignments. "
        "It supports CRUD operations, joins "
        "and relational constraints."
    ),

    "machine_learning.txt": (
        "Machine Learning is a subset of Artificial "
        "Intelligence that enables computer systems "
        "to learn patterns from data. "
        "Supervised learning uses labelled datasets. "
        "Unsupervised learning identifies patterns "
        "without labelled examples."
    ),

    "cloud.txt": (
        "Cloud computing provides computing resources "
        "over the internet. Amazon EC2 provides "
        "virtual servers, while Amazon S3 provides "
        "object storage. Cloud platforms support "
        "scalability and flexible resource allocation."
    ),

    "database.txt": (
        "Database normalization organizes relational "
        "data to reduce redundancy. "
        "First normal form requires atomic values. "
        "Second normal form removes partial dependencies. "
        "Third normal form removes transitive dependencies."
    )
}


# Index synthetic documents

with TemporaryDirectory(
    prefix="rag_calibration_"
) as temp_dir:

    directory = Path(temp_dir)

    for filename, content in documents.items():

        file_path = directory / filename

        file_path.write_text(
            content,
            encoding="utf-8"
        )

        count = retriever.index_document(
            file_path
        )

        print(
            f"Indexed {filename}: {count} chunks"
        )


total_chunks = retriever.get_total_chunks()

print(f"\nTotal indexed chunks: {total_chunks}")


# Manually labelled evaluation questions
# Rewritten queries are predefined to avoid API calls.

test_cases = [

    {
        "id": "Q1",
        "original": (
            "What technologies are used in the "
            "career placement prediction system?"
        ),
        "rewritten": (
            "career placement prediction system technologies"
        ),
        "relevant": {"placement.txt"}
    },

    {
        "id": "Q2",
        "original": (
            "How does the deepfake detection system "
            "process and classify videos?"
        ),
        "rewritten": (
            "deepfake detection video preprocessing classification"
        ),
        "relevant": {"deepfake.txt"}
    },

    {
        "id": "Q3",
        "original": (
            "How many tables are present in the "
            "employee management database?"
        ),
        "rewritten": (
            "employee management database number of tables"
        ),
        "relevant": {"employee.txt"}
    },

    {
        "id": "Q4",
        "original": (
            "What is the difference between supervised "
            "and unsupervised learning?"
        ),
        "rewritten": (
            "supervised unsupervised learning differences"
        ),
        "relevant": {"machine_learning.txt"}
    },

    {
        "id": "Q5",
        "original": (
            "Which cloud service provides object storage?"
        ),
        "rewritten": (
            "cloud computing object storage service"
        ),
        "relevant": {"cloud.txt"}
    },

    {
        "id": "Q6",
        "original": (
            "What are the first three normal forms "
            "in database normalization?"
        ),
        "rewritten": (
            "database normalization first second third normal forms"
        ),
        "relevant": {"database.txt"}
    },

    {
        "id": "Q7",
        "original": (
            "Explain the objectives and technologies "
            "of the placement prediction, deepfake detection "
            "and employee management projects."
        ),
        "rewritten": (
            "placement deepfake employee management "
            "projects objectives technologies"
        ),
        "relevant": {
            "placement.txt",
            "deepfake.txt",
            "employee.txt"
        }
    },

    {
        "id": "Q8",
        "original": (
            "Who won the FIFA World Cup in 1998?"
        ),
        "rewritten": (
            "FIFA World Cup winner 1998"
        ),
        "relevant": set()
    },

    {
        "id": "Q9",
        "original": (
            "What is the capital city of Japan?"
        ),
        "rewritten": (
            "Japan capital city"
        ),
        "relevant": set()
    },

    {
        "id": "Q10",
        "original": (
            "How do you prepare chocolate cake?"
        ),
        "rewritten": (
            "chocolate cake preparation recipe"
        ),
        "relevant": set()
    },

    {
        "id": "Q11",
        "original": (
            "What is the monthly salary of the "
            "employee named John?"
        ),
        "rewritten": (
            "employee John monthly salary amount"
        ),
        "relevant": set()
    },

    {
        "id": "Q12",
        "original": (
            "What was the exact training accuracy "
            "of the placement prediction model?"
        ),
        "rewritten": (
            "placement prediction model training accuracy"
        ),
        "relevant": set()
    }
]


original_records = []

rewritten_records = []


# Compare scores using identical candidate chunks

for case in test_cases:

    print("\n" + "=" * 70)

    print(f"Question ID: {case['id']}")

    print(f"Original: {case['original']}")

    print(f"Rewritten: {case['rewritten']}")

    print(
        "Expected sources:",
        sorted(case["relevant"])
    )

    # Retrieve all available chunks for evaluation

    candidates = retriever.retrieve(
        case["rewritten"],
        top_k=total_chunks,
        mode="hybrid",
        rerank=False
    )

    # Approach A: Original question

    original_results = retriever.rerank_results(
        case["original"],
        candidates,
        top_k=len(candidates)
    )

    # Approach B: Rewritten question

    rewritten_results = retriever.rerank_results(
        case["rewritten"],
        candidates,
        top_k=len(candidates)
    )

    rewritten_scores = {

        result["metadata"]["source"]: (
            result["rerank_score"]
        )

        for result in rewritten_results
    }

    print("\nSOURCE SCORE COMPARISON")

    print("-" * 70)

    for result in original_results:

        source = result["metadata"]["source"]

        original_score = result["rerank_score"]

        rewritten_score = rewritten_scores[source]

        relevant = source in case["relevant"]

        label = (
            "RELEVANT"
            if relevant
            else "IRRELEVANT"
        )

        original_records.append({
            "question_id": case["id"],
            "source": source,
            "score": original_score,
            "relevant": relevant
        })

        rewritten_records.append({
            "question_id": case["id"],
            "source": source,
            "score": rewritten_score,
            "relevant": relevant
        })

        print(f"\nSource: {source}")

        print(f"Expected label: {label}")

        print(
            f"Semantic score: "
            f"{result.get('semantic_score')}"
        )

        print(
            f"Keyword score: "
            f"{result.get('keyword_score')}"
        )

        print(
            f"Hybrid score: "
            f"{result['score']:.6f}"
        )

        print(
            f"Original rerank score: "
            f"{original_score:.4f}"
        )

        print(
            f"Rewritten rerank score: "
            f"{rewritten_score:.4f}"
        )


# Calculate threshold performance

def evaluate_threshold(records, threshold):

    tp = 0
    fp = 0
    tn = 0
    fn = 0

    for record in records:

        predicted = (
            record["score"] >= threshold
        )

        actual = record["relevant"]

        if predicted and actual:
            tp += 1

        elif predicted and not actual:
            fp += 1

        elif not predicted and not actual:
            tn += 1

        else:
            fn += 1

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    accuracy = (
        (tp + tn) / len(records)
        if records
        else 0.0
    )

    false_rejection_rate = (
        fn / (tp + fn)
        if tp + fn > 0
        else 0.0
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
        "false_rejection_rate": false_rejection_rate
    }


# Evaluate candidate thresholds

thresholds = [
    -12.0,
    -11.0,
    -10.0,
    -9.0,
    -8.0,
    -7.0,
    -6.0,
    -5.0,
    -4.0,
    -3.0,
    -2.0,
    -1.0,
    0.0,
    1.0,
    2.0,
    3.0,
    4.0,
    5.0
]


def print_evaluation(name, records):

    print("\n" + "=" * 85)

    print(name)

    print("=" * 85)

    relevant_scores = [

        record["score"]

        for record in records

        if record["relevant"]
    ]

    irrelevant_scores = [

        record["score"]

        for record in records

        if not record["relevant"]
    ]

    print(
        f"Relevant pairs: {len(relevant_scores)}"
    )

    print(
        f"Irrelevant pairs: {len(irrelevant_scores)}"
    )

    print(
        f"Relevant score range: "
        f"{min(relevant_scores):.4f} to "
        f"{max(relevant_scores):.4f}"
    )

    print(
        f"Irrelevant score range: "
        f"{min(irrelevant_scores):.4f} to "
        f"{max(irrelevant_scores):.4f}"
    )

    print(
        f"Average relevant score: "
        f"{sum(relevant_scores) / len(relevant_scores):.4f}"
    )

    print(
        f"Average irrelevant score: "
        f"{sum(irrelevant_scores) / len(irrelevant_scores):.4f}"
    )

    print("\nTHRESHOLD EVALUATION")

    print("-" * 85)

    print(
        f"{'Threshold':>10}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
        f"{'F1':>10}"
        f"{'Accuracy':>12}"
        f"{'False Reject':>15}"
    )

    evaluations = []

    for threshold in thresholds:

        metrics = evaluate_threshold(
            records,
            threshold
        )

        evaluations.append(metrics)

        print(
            f"{threshold:>10.1f}"
            f"{metrics['precision']:>12.4f}"
            f"{metrics['recall']:>10.4f}"
            f"{metrics['f1']:>10.4f}"
            f"{metrics['accuracy']:>12.4f}"
            f"{metrics['false_rejection_rate']:>15.4f}"
        )

    best = max(
        evaluations,
        key=lambda item: (
            item["f1"],
            item["recall"],
            item["precision"]
        )
    )

    print("\nBEST EXPERIMENTAL THRESHOLD")

    for key, value in best.items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    return best


original_best = print_evaluation(
    "APPROACH A - ORIGINAL QUESTION RERANKING",
    original_records
)


rewritten_best = print_evaluation(
    "APPROACH B - REWRITTEN QUESTION RERANKING",
    rewritten_records
)


print("\n" + "=" * 70)

print("FINAL APPROACH COMPARISON")

print("=" * 70)

print(
    f"Original question F1: "
    f"{original_best['f1']:.4f}"
)

print(
    f"Rewritten question F1: "
    f"{rewritten_best['f1']:.4f}"
)

print(
    f"Original experimental threshold: "
    f"{original_best['threshold']}"
)

print(
    f"Rewritten experimental threshold: "
    f"{rewritten_best['threshold']}"
)


if original_best["f1"] > rewritten_best["f1"]:

    print(
        "\nOriginal question reranking performed "
        "better on this evaluation dataset."
    )

elif rewritten_best["f1"] > original_best["f1"]:

    print(
        "\nRewritten question reranking performed "
        "better on this evaluation dataset."
    )

else:

    print(
        "\nBoth approaches achieved the same "
        "best F1-score on this dataset."
    )


print(
    "\nNote: These thresholds are experimental "
    "and require further validation."
)

print("\nRelevance calibration evaluation completed!")
