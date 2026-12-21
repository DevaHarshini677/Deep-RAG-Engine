
from pathlib import Path

import pymupdf
from docx import Document


# Extract text from PDF files
def load_pdf(file_path):
    documents = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text()

            if text.strip():
                documents.append({
                    "text": text,
                    "metadata": {
                        "source": Path(file_path).name,
                        "file_type": "pdf",
                        "page": page_number
                    }
                })

    return documents


# Extract text from Word documents
def load_docx(file_path):
    document = Document(file_path)

    text = "\n".join(
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    )

    return [{
        "text": text,
        "metadata": {
            "source": Path(file_path).name,
            "file_type": "docx",
            "page": None
        }
    }] if text.strip() else []


# Extract text from TXT files
def load_txt(file_path):
    with open(file_path, "r", encoding="utf-8-sig") as file:
        text = file.read()

    return [{
        "text": text,
        "metadata": {
            "source": Path(file_path).name,
            "file_type": "txt",
            "page": None
        }
    }] if text.strip() else []


# Automatically identify and load documents
def load_document(file_path):
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)

    elif extension == ".docx":
        return load_docx(file_path)

    elif extension == ".txt":
        return load_txt(file_path)

    else:
        raise ValueError(f"Unsupported file format: {extension}")
