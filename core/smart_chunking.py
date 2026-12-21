
import re
from uuid import uuid4


class SmartChunker:

    def __init__(
        self,
        chunk_size=150,
        overlap=30,
        tokenizer=None,
        max_tokens=256
    ):

        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive")

        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("Invalid overlap size")

        if max_tokens <= 0:
            raise ValueError("Token limit must be positive")

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens

    def split_sentences(self, text):

        text = text.strip()

        if not text:
            return []

        sentences = re.split(
            r"(?<=[.!?])\s+|\n{2,}",
            text
        )

        return [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

    def count_words(self, text):

        return len(text.split())

    def count_tokens(self, text):

        if self.tokenizer is None:
            return self.count_words(text)

        return len(
            self.tokenizer.encode(
                text,
                add_special_tokens=True,
                truncation=False,
                verbose=False
            )
        )

    def fits(self, text):

        return (
            self.count_words(text) <= self.chunk_size
            and self.count_tokens(text) <= self.max_tokens
        )

    def split_long_sentence(self, sentence):

        words = sentence.split()

        parts = []
        current = []

        for word in words:

            candidate = " ".join(current + [word])

            if not self.fits(candidate):

                if current:
                    parts.append(" ".join(current))

                if not self.fits(word):
                    raise ValueError(
                        "A single word exceeds the token limit"
                    )

                current = [word]

            else:
                current.append(word)

        if current:
            parts.append(" ".join(current))

        return parts

    def get_overlap(self, sentences):

        if self.overlap == 0:
            return []

        selected = []
        total_words = 0

        for sentence in reversed(sentences):

            words = self.count_words(sentence)

            if total_words + words > self.overlap:
                break

            selected.insert(0, sentence)
            total_words += words

        return selected

    def chunk_text(self, text):

        sentences = self.split_sentences(text)

        units = []

        for sentence in sentences:

            if self.fits(sentence):
                units.append(sentence)

            else:
                units.extend(
                    self.split_long_sentence(sentence)
                )

        chunks = []
        current = []

        for sentence in units:

            candidate = " ".join(
                current + [sentence]
            )

            if current and not self.fits(candidate):

                chunks.append(" ".join(current))

                current = self.get_overlap(current)

                while current and not self.fits(
                    " ".join(current + [sentence])
                ):
                    current.pop(0)

            current.append(sentence)

        if current:
            chunks.append(" ".join(current))

        return chunks

    def chunk_documents(self, documents):

        all_chunks = []

        for document in documents:

            chunks = self.chunk_text(
                document["text"]
            )

            for index, text in enumerate(
                chunks,
                start=1
            ):

                metadata = document["metadata"].copy()

                metadata.update({
                    "chunk_id": str(uuid4()),
                    "chunk_number": index,
                    "word_count": self.count_words(text),
                    "chunking_method": "sentence_aware"
                })

                all_chunks.append({
                    "text": text,
                    "metadata": metadata
                })

        return all_chunks
