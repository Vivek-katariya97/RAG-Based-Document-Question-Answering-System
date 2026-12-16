"""Runs against the real FAISS index. Skipped where faiss-cpu cannot load."""

import pytest

pytest.importorskip("faiss", exc_type=ImportError)

from rag_qa.vectorstore import build_faiss_index  # noqa: E402


def test_faiss_scores_are_cosine_similarity(embeddings, sample_docs):
    store = build_faiss_index(sample_docs, embeddings)
    results = store.similarity_search_with_score("python language guido", k=3)
    top_doc, top_score = results[0]
    assert top_doc.metadata["source"] == "python.txt"
    # Normalized vectors + inner product index => scores are cosine similarities in [-1, 1].
    assert all(-1.0001 <= score <= 1.0001 for _, score in results)
    assert top_score == max(score for _, score in results)


def test_faiss_index_rejects_empty_input(embeddings):
    with pytest.raises(ValueError):
        build_faiss_index([], embeddings)
