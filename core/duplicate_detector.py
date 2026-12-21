
import hashlib
import re
import unicodedata

from pathlib import Path


class DuplicateDetector:

    def __init__(self):

        self.file_hashes = {}

        self.content_hashes = {}

    def calculate_file_hash(self, file_path):

        file_path = Path(file_path)

        if not file_path.is_file():

            raise FileNotFoundError(
                f"File not found: {file_path}"
            )

        sha256 = hashlib.sha256()

        with open(file_path, "rb") as file:

            for block in iter(
                lambda: file.read(65536),
                b""
            ):

                sha256.update(block)

        return sha256.hexdigest()

    def normalize_content(self, text):

        if not isinstance(text, str):

            raise TypeError(
                "Content must be a string"
            )

        text = unicodedata.normalize(
            "NFC",
            text
        )

        text = re.sub(
            r"\s+",
            " ",
            text
        ).strip()

        return text

    def calculate_content_hash(self, documents):

        combined_text = "\n".join(

            document["text"]

            for document in documents
        )

        normalized = self.normalize_content(
            combined_text
        )

        if not normalized:

            raise ValueError(
                "Document content cannot be empty"
            )

        return hashlib.sha256(

            normalized.encode("utf-8")

        ).hexdigest()

    def check_file_duplicate(self, file_hash):

        return self.file_hashes.get(
            file_hash
        )

    def check_content_duplicate(
        self,
        content_hash
    ):

        return self.content_hashes.get(
            content_hash
        )

    def check_duplicate(
        self,
        file_hash,
        content_hash=None
    ):

        existing_file = (
            self.check_file_duplicate(
                file_hash
            )
        )

        if existing_file is not None:

            return {

                "is_duplicate": True,

                "duplicate_type": "file",

                "original_document": (
                    existing_file.copy()
                )
            }

        if content_hash is not None:

            existing_content = (
                self.check_content_duplicate(
                    content_hash
                )
            )

            if existing_content is not None:

                return {

                    "is_duplicate": True,

                    "duplicate_type": "content",

                    "original_document": (
                        existing_content.copy()
                    )
                }

        return {

            "is_duplicate": False,

            "duplicate_type": None,

            "original_document": None
        }

    def register_document(
        self,
        file_path,
        file_hash,
        content_hash,
        chunk_count
    ):

        if chunk_count <= 0:

            raise ValueError(
                "Chunk count must be positive"
            )

        duplicate = self.check_duplicate(
            file_hash,
            content_hash
        )

        if duplicate["is_duplicate"]:

            return False

        record = {

            "source": Path(file_path).name,

            "file_hash": file_hash,

            "content_hash": content_hash,

            "chunk_count": chunk_count
        }

        self.file_hashes[file_hash] = (
            record.copy()
        )

        self.content_hashes[content_hash] = (
            record.copy()
        )

        return True

    def get_statistics(self):

        return {

            "unique_documents": len(
                self.content_hashes
            ),

            "registered_file_hashes": len(
                self.file_hashes
            ),

            "registered_content_hashes": len(
                self.content_hashes
            ),

            "total_registered_chunks": sum(

                record["chunk_count"]

                for record in
                self.content_hashes.values()
            )
        }

    def clear(self):

        self.file_hashes.clear()

        self.content_hashes.clear()
