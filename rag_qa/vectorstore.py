"""Embeddings and the FAISS vector index."""

from typing import List

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def get_embeddings(model_name: str) -> Embeddings:
    """Local sentence-transformers model. Vectors are L2-normalized, so the
    inner product used by the index equals cosine similarity."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )


def build_faiss_index(chunks: List[Document], embeddings: Embeddings):
    """Build an exact inner-product FAISS index (IndexFlatIP) over the chunks."""
    from langchain_community.vectorstores import FAISS
    from langchain_community.vectorstores.utils import DistanceStrategy

    if not chunks:
        raise ValueError("No text chunks to index. Are the documents empty or scanned images?")

    return FAISS.from_documents(
        chunks,
        embeddings,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )
