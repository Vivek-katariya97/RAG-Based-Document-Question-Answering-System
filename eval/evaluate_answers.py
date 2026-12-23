"""End-to-end answer evaluation on SQuAD v2, including unanswerable questions.

SQuAD v2 contains questions whose answer is NOT in the passage. A system that
hallucinates will answer them anyway; a grounded one should refuse. This script
measures both sides:

  - unanswerable questions: refused, or answered anyway (likely hallucination)
  - answerable questions: reply contains a gold answer, or was wrongly refused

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
import unicodedata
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
RECORDS_FILE = OUT_DIR / "answer_records_results.json"
SYSTEMS = ["naive", "grounded"]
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


def normalize(text: str) -> str:
    """Ignore case, punctuation and unicode variants: '3,600' == '3600', '61.1 %' == '61.1%'."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"[^\w\s.]|_", " ", text)
    return " ".join(text.split())


def contains_answer(text: str, gold: list) -> bool:
    text = f" {normalize(text)} "
    return any(re.search(rf"(?<!\w){re.escape(normalize(g))}(?!\w)", text) for g in gold)


def score(records) -> dict:
    stats = {}
    for name in SYSTEMS:
        s = {"answerable": 0, "correct": 0, "wrongly_refused": 0, "unanswerable": 0, "refused": 0}
        for r in records:
            if r["gold"]:
                s["answerable"] += 1
                s["correct"] += contains_answer(r[name], r["gold"])
                s["wrongly_refused"] += is_refusal(r[name])
            else:
                s["unanswerable"] += 1
                s["refused"] += is_refusal(r[name])
        stats[name] = s
    return stats


def ratio(part: int, whole: int) -> str:
    return f"{part / whole:.0%} ({part}/{whole})" if whole else "n/a"


def write_report(records, n_questions, n_docs, settings):
    stats = score(records)
    first = stats[SYSTEMS[0]]
    lines = [
        f"## Answers: {len(records)} SQuAD v2 questions ({first['answerable']} answerable, "
        f"{first['unanswerable']} unanswerable) over {n_docs} passages"
        + (f" (partial: {len(records)}/{n_questions})" if len(records) < n_questions else ""),
        "",
        f"LLM: `{settings.llm_model}` · chunk {settings.chunk_size}/{settings.chunk_overlap} · "
        f"top-k {settings.top_k} · min relevance {settings.min_relevance}",
        "",
        "| System | Unanswerable: answered anyway | Unanswerable: refused | Answerable: correct | Answerable: wrongly refused |",
        "|---|---|---|---|---|",
    ]
    for name, s in stats.items():
        lines.append(
            f"| {name} | {ratio(s['unanswerable'] - s['refused'], s['unanswerable'])} | "
            f"{ratio(s['refused'], s['unanswerable'])} | {ratio(s['correct'], s['answerable'])} | "
            f"{ratio(s['wrongly_refused'], s['answerable'])} |"
        )
    (OUT_DIR / "answer_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    RECORDS_FILE.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=int, default=500)
    parser.add_argument("--questions", type=int, default=40,
                        help="each uses up to 2 requests; Groq's free tier allowed 100 per day")
    parser.add_argument("--delay", type=float, default=4.0, help="seconds between calls (free-tier rate limit)")
    parser.add_argument("--rescore", action="store_true", help="rescore saved answers without calling the LLM")
    args = parser.parse_args()

    settings = Settings()
    if args.rescore:
        records = json.loads(RECORDS_FILE.read_text(encoding="utf-8"))
        write_report(records, len(records), args.docs, settings)
        return

    docs, sample = load_squad_v2(args.docs, args.questions)
    chunks = split_documents(docs, settings.chunk_size, settings.chunk_overlap)
    store = build_faiss_index(chunks, get_embeddings(settings.embedding_model))
    llm = get_llm(settings.llm_model)

    grounded = RAGPipeline(store, llm, top_k=settings.top_k, min_relevance=settings.min_relevance)
    naive_retriever = RAGPipeline(store, llm, top_k=settings.top_k, min_relevance=-1.0)
    naive_chain = NAIVE_PROMPT | llm | StrOutputParser()

    records = []
    for i, row in enumerate(sample, 1):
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
            if is_daily_limit(e):
                print("Daily request limit reached, stopping early.", flush=True)
                break
            continue
        records.append({"question": row["question"], "gold": row["answers"]["text"], **outputs})
        print(f"{i}/{len(sample)} done", flush=True)
        if i % 10 == 0:
            write_report(records, len(sample), len(docs), settings)
        time.sleep(args.delay)

    if not records:
        sys.exit("No questions were answered, so there is nothing to report.")
    write_report(records, len(sample), len(docs), settings)


if __name__ == "__main__":
    main()
