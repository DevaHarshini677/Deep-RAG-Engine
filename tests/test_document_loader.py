
from pathlib import Path

import pymupdf
from docx import Document
from core.document_loader import load_document

DATA_DIR = Path("data/documents")
DATA_DIR.mkdir(parents=True, exist_ok=True)

sample_text = (
    "Retrieval-Augmented Generation combines information "
    "retrieval with large language models to generate "
    "context-aware responses."
)

# Create sample PDF
pdf_path = DATA_DIR / "sample.pdf"

with pymupdf.open() as pdf:
    page = pdf.new_page()
    page.insert_textbox(
        pymupdf.Rect(50, 50, 550, 200),
        sample_text,
        fontsize=12
    )
    pdf.save(pdf_path)

# Create sample DOCX
docx_path = DATA_DIR / "sample.docx"

document = Document()
document.add_paragraph(sample_text)
document.save(docx_path)

# Test all supported document formats
for extension in ["txt", "pdf", "docx"]:
    file_path = DATA_DIR / f"sample.{extension}"
    result = load_document(file_path)

    assert result, f"No text extracted from {file_path}"
    assert "Retrieval-Augmented Generation" in result[0]["text"]
    assert result[0]["metadata"]["source"] == file_path.name
    assert result[0]["metadata"]["file_type"] == extension

    if extension == "pdf":
        assert result[0]["metadata"]["page"] == 1

    print(f"\n{extension.upper()} TEST PASSED")
    print(result)

print("\nAll document loader tests passed!")
