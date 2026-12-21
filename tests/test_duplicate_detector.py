
from pathlib import Path
from tempfile import TemporaryDirectory

from docx import Document

from core.duplicate_detector import DuplicateDetector
from core.document_loader import load_document
from core.text_cleaner import clean_documents


print("Initializing Duplicate Detector Tests...")


detector = DuplicateDetector()


with TemporaryDirectory() as temp_dir:

    directory = Path(temp_dir)

    original = directory / "original.txt"

    renamed = directory / "renamed.txt"

    formatted = directory / "formatted.txt"

    different = directory / "faiss.txt"

    docx_file = directory / "original.docx"


    text = (
        "Machine Learning allows systems "
        "to learn patterns from data."
    )


    original.write_text(
        text,
        encoding="utf-8"
    )

    renamed.write_bytes(
        original.read_bytes()
    )

    formatted.write_text(
        "Machine Learning allows systems\n"
        "to learn patterns   from data.",
        encoding="utf-8"
    )

    different.write_text(
        "FAISS performs efficient "
        "vector similarity search.",
        encoding="utf-8"
    )


    document = Document()

    document.add_paragraph(text)

    document.save(docx_file)


    # Test 1: SHA-256 file hash

    original_hash = (
        detector.calculate_file_hash(original)
    )

    assert len(original_hash) == 64

    assert original_hash == (
        detector.calculate_file_hash(original)
    )

    print("\nFILE HASH TEST PASSED")


    # Test 2: Identical renamed file

    renamed_hash = (
        detector.calculate_file_hash(renamed)
    )

    assert original_hash == renamed_hash

    print("\nRENAMED FILE HASH TEST PASSED")


    # Test 3: Different file hashes

    different_hash = (
        detector.calculate_file_hash(different)
    )

    assert original_hash != different_hash

    print("\nDIFFERENT FILE HASH TEST PASSED")


    # Extract and clean documents

    original_docs = clean_documents(
        load_document(original)
    )

    formatted_docs = clean_documents(
        load_document(formatted)
    )

    different_docs = clean_documents(
        load_document(different)
    )

    docx_docs = clean_documents(
        load_document(docx_file)
    )


    # Test 4: Content hash generation

    content_hash = (
        detector.calculate_content_hash(
            original_docs
        )
    )

    assert len(content_hash) == 64

    print("\nCONTENT HASH TEST PASSED")


    # Test 5: Whitespace normalization

    formatted_hash = (
        detector.calculate_content_hash(
            formatted_docs
        )
    )

    assert content_hash == formatted_hash

    assert original_hash != (
        detector.calculate_file_hash(formatted)
    )

    print("\nCONTENT NORMALIZATION TEST PASSED")


    # Test 6: Cross-format content hashing

    docx_content_hash = (
        detector.calculate_content_hash(
            docx_docs
        )
    )

    assert content_hash == docx_content_hash

    assert original_hash != (
        detector.calculate_file_hash(docx_file)
    )

    print("\nCROSS FORMAT CONTENT HASH TEST PASSED")


    # Test 7: Unique document detection

    unique = detector.check_duplicate(
        original_hash,
        content_hash
    )

    assert unique["is_duplicate"] is False

    assert unique["duplicate_type"] is None

    print("\nUNIQUE DOCUMENT TEST PASSED")


    # Test 8: Document registration

    registered = detector.register_document(
        original,
        original_hash,
        content_hash,
        chunk_count=1
    )

    assert registered is True

    print("\nDOCUMENT REGISTRATION TEST PASSED")


    # Test 9: File duplicate detection

    duplicate_file = detector.check_duplicate(
        renamed_hash
    )

    assert duplicate_file["is_duplicate"]

    assert duplicate_file["duplicate_type"] == (
        "file"
    )

    assert (
        duplicate_file["original_document"]
        ["source"] == "original.txt"
    )

    print("\nFILE DUPLICATE DETECTION TEST PASSED")


    # Test 10: Content duplicate detection

    duplicate_content = detector.check_duplicate(

        detector.calculate_file_hash(formatted),

        formatted_hash
    )

    assert duplicate_content["is_duplicate"]

    assert duplicate_content["duplicate_type"] == (
        "content"
    )

    print("\nCONTENT DUPLICATE DETECTION TEST PASSED")


    # Test 11: Cross-format duplicate detection

    cross_format = detector.check_duplicate(

        detector.calculate_file_hash(docx_file),

        docx_content_hash
    )

    assert cross_format["is_duplicate"]

    assert cross_format["duplicate_type"] == (
        "content"
    )

    print("\nCROSS FORMAT DUPLICATE TEST PASSED")


    # Test 12: Duplicate registration protection

    duplicate_registration = (
        detector.register_document(

            renamed,

            renamed_hash,

            content_hash,

            chunk_count=1
        )
    )

    assert duplicate_registration is False

    assert detector.get_statistics()[
        "unique_documents"
    ] == 1

    print("\nDUPLICATE REGISTRATION PROTECTION PASSED")


    # Test 13: Different content registration

    different_content_hash = (
        detector.calculate_content_hash(
            different_docs
        )
    )

    assert different_content_hash != content_hash

    assert not detector.check_duplicate(

        different_hash,

        different_content_hash

    )["is_duplicate"]

    assert detector.register_document(

        different,

        different_hash,

        different_content_hash,

        chunk_count=1
    )

    print("\nDIFFERENT DOCUMENT REGISTRATION PASSED")


    # Test 14: Registry statistics

    statistics = detector.get_statistics()

    assert statistics["unique_documents"] == 2

    assert statistics["registered_file_hashes"] == 2

    assert statistics["registered_content_hashes"] == 2

    assert statistics["total_registered_chunks"] == 2

    print("\nREGISTRY STATISTICS TEST PASSED")


    # Test 15: Missing file protection

    try:

        detector.calculate_file_hash(
            directory / "missing.txt"
        )

    except FileNotFoundError:

        print("\nMISSING FILE PROTECTION TEST PASSED")

    else:

        raise AssertionError(
            "Missing file should raise FileNotFoundError"
        )


    # Test 16: Empty content protection

    try:

        detector.calculate_content_hash(
            [{"text": "   "}]
        )

    except ValueError:

        print("\nEMPTY CONTENT PROTECTION TEST PASSED")

    else:

        raise AssertionError(
            "Empty content should raise ValueError"
        )


    # Test 17: Invalid chunk count

    try:

        detector.register_document(

            original,

            original_hash,

            content_hash,

            chunk_count=0
        )

    except ValueError:

        print("\nINVALID CHUNK COUNT TEST PASSED")

    else:

        raise AssertionError(
            "Invalid chunk count should raise ValueError"
        )


    # Test 18: Case-sensitive content preservation

    assert detector.calculate_content_hash(
        [{"text": "Python"}]
    ) != detector.calculate_content_hash(
        [{"text": "python"}]
    )

    print("\nCASE PRESERVATION TEST PASSED")


    # Display final statistics

    print("\n" + "=" * 50)

    print("DUPLICATE DETECTION SUMMARY")

    print("=" * 50)

    print("Original file:", original.name)

    print("Original SHA-256:", original_hash)

    print("Content SHA-256:", content_hash)

    print(
        "Renamed file duplicate:",
        duplicate_file["is_duplicate"]
    )

    print(
        "Formatted file duplicate:",
        duplicate_content["is_duplicate"]
    )

    print(
        "DOCX content duplicate:",
        cross_format["is_duplicate"]
    )

    print(
        "Unique documents:",
        statistics["unique_documents"]
    )

    print(
        "Registered chunks:",
        statistics["total_registered_chunks"]
    )


    # Test 19: Registry reset

    detector.clear()

    assert detector.get_statistics()[
        "unique_documents"
    ] == 0

    assert detector.get_statistics()[
        "total_registered_chunks"
    ] == 0

    print("\nREGISTRY RESET TEST PASSED")


print("\nAll duplicate detector tests passed!")
