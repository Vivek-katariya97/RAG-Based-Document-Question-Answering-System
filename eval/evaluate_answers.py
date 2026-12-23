"""End-to-end answer evaluation on SQuAD v2, including unanswerable questions.

SQuAD v2 contains questions whose answer is NOT in the passage. A system that
hallucinates will answer them anyway; a grounded one should refuse. This script
measures both sides:

  - answer accuracy:   answerable questions where the reply contains a gold answer
  - correct refusals:  unanswerable questions where the system refuses
  - hallucination rate: unanswerable questions answered anyway

It compares the grounded pipeline with a naive baseline prompt that just says
"answer the question using the context". Needs GROQ_API_KEY.

    python -m eval.evaluate_answers --docs 500 --questions 40
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from rag_qa.config import Settings
from rag_qa.ingest import split_documents
from rag_qa.llm import get_llm
from rag_qa.pipeline import RAGPipeline, format_context
from rag_qa.vectorstore import build_faiss_index, get_embeddings

OUT_DIR = Path(__file__).parent
REFUSAL_PATTERN = re.compile(
    r"(don't|do not|doesn't|does not|didn't|did not|cannot|can't|isn't|is not|not|no) "
    r"(\w+ ){0,3}?(know|contain|mention|mentioned|specify|specified|state|stated|provide|provided|"
    r"include|indicate|identify|say|information|answer|determine|enough)\b"
)

NAIVE_PROMPT = ChatPromptTemplate.from_messages(
    [("system", "Answer the question using the context.\n\nContext:\n{context}"), ("human", "{question}")]
)


def load_squad_v2(n_docs: int, n_questions: int, seed: int = 0):
    from datasets import load_dataset

    data = load_dataset("rajpurkar/squad_v2", split="validation")
    passages, rows = {}, []
    for row in data:
        if row["context"] not in passages:
            if len(passages) == n_docs:
                continue
            passages[row["context"]] = f"doc_{len(passages):03d}"
        rows.append(row)
    docs = [Document(page_content=c, metadata={"source": s}) for c, s in passages.items()]

    answerable = [r for r in rows if r["answers"]["text"]]
    unanswerable = [r for r in rows if not r["answers"]["text"]]
    rng = random.Random(seed)
    half = n_questions // 2
    sample = rng.sample(answerable, half) + rng.sample(unanswerable, n_questions - half)
    rng.shuffle(sample)  # keep both kinds represented if the run stops early
    return docs, sample


def is_daily_limit(error: Exception) -> bool:
    return "per day" in str(error)


def with_retry(fn, attempts: int = 3, wait: float = 20.0):
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as e:
            if is_daily_limit(e) or attempt == attempts - 1:
                raise
            time.sleep(wait)


def is_refusal(text: str) -> bool:
    return bool(REFUSAL_PATTERN.search(text.lower().replace("\u2019", "'")))


def write_report(stats, n_questions, n_docs, settings, skipped, final=False):
    done = stats["naive"]["answerable"] + stats["naive"]["unanswerable"]
    lines = [
        f"## Answers: {done} SQuAD v2 questions ({stats['naive']['answerable']} answerable, "
        f"{stats['naive']['unanswerable']} unanswerable) over {n_docs} passages"
        + ("" if final else f" (partial: {done}/{n_questions})"),
        "",
        f"LLM: `{settings.llm_model}` · chunk {settings.chunk_size}/{settings.chunk_overlap} · "
        f"top-k {settings.top_k} · min relevance {settings.min_relevance}"
        + (f" · {skipped} questions skipped after API errors" if skipped else ""),
        "",
        "| Prompt | Answer accuracy | Correct refusals | Hallucination rate |",
        "|---|---|---|---|",
    ]
    for name, s in stats.items():
        n_ans, n_un = s["answerable"], s["unanswerable"]
        acc = f"{s['correct'] / n_ans:.1%} ({s['correct']}/{n_ans})" if n_ans else "n/a"
        ref = f"{s['refused'] / n_un:.1%} ({s['refused']}/{n_un})" if n_un else "n/a"
        hall = f"{1 - s['refused'] / n_un:.1%} ({n_un - s['refused']}/{n_un})" if n_un else "n/a"
        lines.append(f"| {name} | {acc} | {ref} | {hall} |")
    (OUT_DIR / "answer_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT_DIR / "answer_results.json").write_text(json.dumps(stats, indent=2))
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=int, default=500)
    parser.add_argument("--questions", type=int, default=40,
                        help="each uses up to 2 requests; Groq's free tier allowed 100 per day")
    parser.add_argument("--delay", type=float, default=4.0, help="seconds between calls (free-tier rate limit)")
    args = parser.parse_args()

    settings = Settings()
    docs, sample = load_squad_v2(args.docs, args.questions)
    chunks = split_documents(docs, settings.chunk_size, settings.chunk_overlap)
    store = build_faiss_index(chunks, get_embeddings(settings.embedding_model))
    llm = get_llm(settings.llm_model)

    grounded = RAGPipeline(store, llm, top_k=settings.top_k, min_relevance=settings.min_relevance)
    naive_retriever = RAGPipeline(store, llm, top_k=settings.top_k, min_relevance=-1.0)
    naive_chain = NAIVE_PROMPT | llm | StrOutputParser()

    skipped = 0
    records = []
    stats = {name: {"answerable": 0, "correct": 0, "unanswerable": 0, "refused": 0} for name in ["naive", "grounded"]}
    for i, row in enumerate(sample, 1):
        gold = [a.lower() for a in row["answers"]["text"]]
        context = format_context(naive_retriever.retrieve(row["question"]))
        try:
            # Retried separately so a failure does not repeat (and pay for) the other call.
            outputs = {
                "naive": with_retry(
                    lambda: naive_chain.invoke({"context": context, "question": row["question"]})
                ),
                "grounded": with_retry(lambda: grounded.ask(row["question"]).answer),
            }
        except Exception as e:  # one failed API call should not sink the whole run
            print(f"Skipping question {i}: {e}", flush=True)
            skipped += 1
            if is_daily_limit(e):
                print("Daily request limit reached, stopping early.", flush=True)
                break
            continue
        for name, text in outputs.items():
            s = stats[name]
            if gold:
                s["answerable"] += 1
                s["correct"] += any(g in text.lower() for g in gold)
            else:
                s["unanswerable"] += 1
                s["refused"] += is_refusal(text)
        records.append({"question": row["question"], "gold": row["answers"]["text"], **outputs})
        print(f"{i}/{len(sample)} done", flush=True)
        if i % 10 == 0:
            write_report(stats, len(sample), len(docs), settings, skipped)
        time.sleep(args.delay)

    write_report(stats, len(sample), len(docs), settings, skipped, final=True)
    (OUT_DIR / "answer_records_results.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not records:
        sys.exit("No questions were answered, so there is nothing to report.")


if __name__ == "__main__":
    main()
