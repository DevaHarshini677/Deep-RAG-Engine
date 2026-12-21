
import re
import unicodedata


def clean_text(text):
    # Normalize Unicode characters
    text = unicodedata.normalize("NFC", text)

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove unwanted control characters
    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]",
        "",
        text
    )

    # Replace multiple spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces around line breaks
    text = re.sub(r" *\n *", "\n", text)

    # Preserve paragraph boundaries
    text = re.sub(r"\n{2,}", "\n\n", text)

    # Replace single line breaks with spaces
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)

    return text.strip()


def clean_documents(documents):
    cleaned_documents = []

    for document in documents:
        cleaned_text = clean_text(document["text"])

        if cleaned_text:
            cleaned_documents.append({
                "text": cleaned_text,
                "metadata": document["metadata"].copy()
            })

    return cleaned_documents
