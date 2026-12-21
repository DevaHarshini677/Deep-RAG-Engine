
from tempfile import TemporaryDirectory
from pathlib import Path

from core.retriever import Retriever


print("Initializing Hybrid Retriever...")

retriever = Retriever(
    chunk_size=150,
    overlap=30,
    retrieval_mode="hybrid"
)


# Test 1: Empty index

assert retriever.retrieve("FAISS") == []

print("\nEMPTY INDEX TEST PASSED")


with TemporaryDirectory() as directory:

    documents = {
        "ml.txt": (
            "Machine Learning allows systems "
            "to learn patterns from data."
        ),
        "faiss.txt": (
            "FAISS performs efficient "
            "vector similarity search."
        ),
        "bm25.txt": (
            "BM25 ranks documents "
            "using keyword relevance."
        ),
        "docker.txt": (
            "Docker packages applications "
            "into containers."
        ),
        "rag.txt": (
            "Retrieval-Augmented Generation "
            "combines retrieval with language models."
        )
    }

    # Test 2: Multi-document indexing

    for filename, text in documents.items():

        path = Path(directory) / filename

        path.write_text(
            text,
            encoding="utf-8"
        )

        retriever.index_document(path)

    assert retriever.get_total_chunks() == 5

    assert (
        retriever.keyword_search.get_total_chunks()
        == 5
    )

    print("\nMULTI-DOCUMENT INDEXING TEST PASSED")

    print(
        "FAISS chunks:",
        retriever.get_total_chunks()
    )

    print(
        "BM25 chunks:",
        retriever.keyword_search.get_total_chunks()
    )


    # Test 3: Semantic retrieval

    query = "FAISS vector similarity"

    semantic = retriever.retrieve(
        query,
        top_k=3,
        mode="semantic"
    )

    assert semantic

    assert (
        semantic[0]["metadata"]["source"]
        == "faiss.txt"
    )

    print("\nSEMANTIC RETRIEVAL TEST PASSED")


    # Test 4: Keyword retrieval

    keyword = retriever.retrieve(
        query,
        top_k=3,
        mode="keyword"
    )

    assert keyword

    assert (
        keyword[0]["metadata"]["source"]
        == "faiss.txt"
    )

    print("\nKEYWORD RETRIEVAL TEST PASSED")


    # Test 5: Hybrid retrieval

    hybrid = retriever.retrieve(
        query,
        top_k=3,
        mode="hybrid"
    )

    assert hybrid

    assert (
        hybrid[0]["metadata"]["source"]
        == "faiss.txt"
    )

    assert hybrid[0]["semantic_rank"] is not None
    assert hybrid[0]["keyword_rank"] is not None

    print("\nHYBRID RETRIEVAL TEST PASSED")


    # Test 6: Compare retrieval modes

    for mode in ["semantic", "keyword", "hybrid"]:

        results = retriever.retrieve(
            query,
            top_k=3,
            mode=mode
        )

        print(f"\n{mode.upper()} SEARCH RESULTS")

        for rank, result in enumerate(
            results,
            start=1
        ):

            print("\nRank:", rank)
            print("Text:", result["text"])

            print(
                "Source:",
                result["metadata"]["source"]
            )

            print(
                "Score:",
                round(result["score"], 6)
            )


    # Test 7: Duplicate chunk removal

    ids = [
        result["metadata"]["chunk_id"]
        for result in hybrid
    ]

    assert len(ids) == len(set(ids))

    print("\nDUPLICATE CHUNK TEST PASSED")


    # Test 8: Index persistence

    index_directory = Path(directory) / "index"

    retriever.save_index(index_directory)

    restored = Retriever(
        retrieval_mode="hybrid"
    )

    restored.load_index(index_directory)

    assert restored.get_total_chunks() == 5

    assert (
        restored.keyword_search.get_total_chunks()
        == 5
    )

    restored_results = restored.retrieve(
        query,
        top_k=3
    )

    assert [
        item["metadata"]["chunk_id"]
        for item in restored_results
    ] == [
        item["metadata"]["chunk_id"]
        for item in hybrid
    ]

    print("\nHYBRID INDEX PERSISTENCE TEST PASSED")


print("\nAll hybrid retriever tests passed!")
