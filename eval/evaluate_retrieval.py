"""Retrieval evaluation on 500 Wikipedia passages from SQuAD v2.

For each chunking setting, every passage is chunked and indexed in FAISS, then
one question per passage is asked. A hit means a retrieved chunk contains the
gold answer text. No LLM or API key is needed.

    python -m eval.evaluate_retrieval --docs 500
"""

import argparse
import json
import time
from pathlib import Path

from langchain_core.documents import Document

from rag_qa.config import Settings
from rag_qa.ingest import split_documents
from rag_qa.vectorstore import build_faiss_index, get_embeddings

CHUNK_SETTINGS = [(200, 30), (300, 45), (500, 75), (800, 120)]
TOP_KS = [1, 3, 5]
OUT_DIR = Path(__file__).parent


def load_squad(n_docs: int):
    """First n unique passages that have an answerable question, plus that question."""
    from datasets import load_dataset

    data = load_dataset("rajpurkar/squad_v2", split="validation")
    docs, questions, seen = [], [], set()
    for row in data:
        context = row["context"]
        if context in seen or not row["answers"]["text"]:
            continue
        seen.add(context)
        doc_id = f"doc_{len(docs):03d}"
        docs.append(Document(page_content=context, metadata={"source": doc_id, "title": row["title"]}))
        questions.append({"question": row["question"], "answers": row["answers"]["text"], "source": doc_id})
        if len(docs) == n_docs:
            break
    return docs, questions


def evaluate(store, questions, top_ks):
    max_k = max(top_ks)
    hits = {k: 0 for k in top_ks}
    doc_hits = {k: 0 for k in top_ks}
    reciprocal_ranks = []
    for q in questions:
        results = store.similarity_search(q["question"], k=max_k)
        answers = [a.lower() for a in q["answers"]]
        rank = next(
            (i + 1 for i, d in enumerate(results) if any(a in d.page_content.lower() for a in answers)),
            None,
        )
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        for k in top_ks:
            if rank and rank <= k:
                hits[k] += 1
            if any(d.metadata["source"] == q["source"] for d in results[:k]):
                doc_hits[k] += 1
    n = len(questions)
    return {
        **{f"answer_hit@{k}": hits[k] / n for k in top_ks},
        **{f"doc_hit@{k}": doc_hits[k] / n for k in top_ks},
        "mrr": sum(reciprocal_ranks) / n,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=int, default=500)
    args = parser.parse_args()

    settings = Settings()
    docs, questions = load_squad(args.docs)
    embeddings = get_embeddings(settings.embedding_model)
    print(f"Loaded {len(docs)} passages and {len(questions)} questions")

    rows = []
    for size, overlap in CHUNK_SETTINGS:
        start = time.perf_counter()
        chunks = split_documents(docs, size, overlap)
        store = build_faiss_index(chunks, embeddings)
        metrics = evaluate(store, questions, TOP_KS)
        avg_chars = sum(len(c.page_content) for c in chunks) / len(chunks)
        row = {
            "chunk_size": size,
            "chunk_overlap": overlap,
            "chunks": len(chunks),
            "avg_chunk_chars": round(avg_chars),
            "context_chars@3": round(avg_chars * 3),
            **{k: round(v, 4) for k, v in metrics.items()},
            "seconds": round(time.perf_counter() - start, 1),
        }
        rows.append(row)
        print(row)

    (OUT_DIR / "retrieval_results.json").write_text(json.dumps(
        {"dataset": "rajpurkar/squad_v2 (validation)", "passages": len(docs),
         "questions": len(questions), "embedding_model": settings.embedding_model, "results": rows},
        indent=2,
    ))

    lines = [
        f"## Retrieval: {len(docs)} passages, {len(questions)} questions",
        "",
        f"Embedding model: `{settings.embedding_model}` · index: FAISS IndexFlatIP (cosine)",
        "",
        "| Chunk size / overlap | Chunks | Answer hit@1 | Answer hit@3 | Answer hit@5 | MRR | Context chars sent (k=3) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['chunk_size']} / {r['chunk_overlap']} | {r['chunks']} | {r['answer_hit@1']:.1%} | "
            f"{r['answer_hit@3']:.1%} | {r['answer_hit@5']:.1%} | {r['mrr']:.3f} | {r['context_chars@3']} |"
        )
    (OUT_DIR / "retrieval_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
