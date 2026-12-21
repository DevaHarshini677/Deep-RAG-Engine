
from core.document_loader import load_document
from core.text_cleaner import clean_text, clean_documents


# Test unwanted whitespace
raw_text = "Artificial   Intelligence\nis powerful.\n\nMachine   Learning."

expected = (
    "Artificial Intelligence is powerful."
    "\n\nMachine Learning."
)

assert clean_text(raw_text) == expected

print("TEXT CLEANING TEST PASSED")


# Test all document formats
for extension in ["txt", "pdf", "docx"]:

    documents = load_document(
        f"data/documents/sample.{extension}"
    )

    cleaned = clean_documents(documents)

    assert cleaned
    assert cleaned[0]["metadata"] == documents[0]["metadata"]
    assert cleaned[0]["text"] == cleaned[0]["text"].strip()

    print(f"\n{extension.upper()} CLEANING TEST PASSED")

    print("Cleaned text:")
    print(cleaned[0]["text"])

    print("Metadata:")
    print(cleaned[0]["metadata"])


print("\nAll text cleaning tests passed!")
