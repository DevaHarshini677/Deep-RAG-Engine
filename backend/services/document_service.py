
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.config import (
    ALLOWED_EXTENSIONS,
    MAX_UPLOAD_SIZE_BYTES,
    MAX_UPLOAD_SIZE_MB
)


class DocumentService:

    def validate_filename(self, filename):

        if not filename or not filename.strip():
            raise ValueError(
                "Filename cannot be empty"
            )

        filename = filename.strip()

        if (
            "/" in filename
            or "\\" in filename
            or ":" in filename
            or filename in {".", ".."}
            or filename.endswith((".", " "))
            or any(ord(char) < 32 for char in filename)
        ):
            raise ValueError(
                "Invalid filename"
            )

        path = Path(filename)

        if path.is_reserved():
            raise ValueError(
                "Reserved filename is not allowed"
            )

        extension = path.suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            raise ValueError(
                "Unsupported file format. "
                "Only PDF, DOCX and TXT are allowed."
            )

        return filename

    def validate_content(self, content):

        if not content:
            raise ValueError(
                "Uploaded file is empty"
            )

        if len(content) > MAX_UPLOAD_SIZE_BYTES:
            raise ValueError(
                f"File size exceeds "
                f"{MAX_UPLOAD_SIZE_MB} MB limit"
            )

    def process_document(
        self,
        filename,
        content,
        rag_service
    ):

        filename = self.validate_filename(
            filename
        )

        self.validate_content(content)

        with TemporaryDirectory(
            prefix="deep_rag_upload_"
        ) as temp_dir:

            file_path = Path(temp_dir) / filename

            file_path.write_bytes(content)

            result = rag_service.index_document(
                file_path
            )

        response = result.copy()

        if response["status"] == "indexed":

            response["message"] = (
                "Document indexed successfully"
            )

        elif response["status"] == "duplicate":

            response["message"] = (
                "Duplicate document detected "
                "and skipped"
            )

        else:

            response["message"] = (
                "Document contains no "
                "extractable text"
            )

        return response


document_service = DocumentService()


def get_document_service():

    return document_service
