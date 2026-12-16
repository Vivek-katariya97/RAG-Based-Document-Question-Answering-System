import math
import re
from typing import List

import pytest
from langchain_core.embeddings import Embeddings


class KeywordEmbeddings(Embeddings):
    """Tiny deterministic bag-of-words embedding so tests need no model download."""

    VOCAB = ["python", "language", "guido", "faiss", "vector", "search", "paris", "france",
             "capital", "pizza", "created", "index"]

    def _embed(self, text: str) -> List[float]:
        words = re.findall(r"[a-z]+", text.lower())
        vec = [float(words.count(w)) for w in self.VOCAB]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


@pytest.fixture
def embeddings():
    return KeywordEmbeddings()


@pytest.fixture
def sample_docs():
    from langchain_core.documents import Document

    return [
        Document(page_content="Python is a programming language created by Guido van Rossum.",
                 metadata={"source": "python.txt"}),
        Document(page_content="FAISS is a library for fast vector similarity search and index building.",
                 metadata={"source": "faiss.pdf", "page": 2}),
        Document(page_content="Paris is the capital of France.",
                 metadata={"source": "geo.txt"}),
    ]
