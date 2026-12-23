# RAG-Based Document Q&A

[![CI](https://github.com/Vivek-katariya97/RAG-Based-Document-Question-Answering-System/actions/workflows/ci.yml/badge.svg)](https://github.com/Vivek-katariya97/RAG-Based-Document-Question-Answering-System/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![FAISS](https://img.shields.io/badge/vector%20DB-FAISS-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Upload PDFs or text files and chat with them. Answers come only from your documents, with numbered citations back to the file and page. When the documents don't contain the answer, the system says so instead of making something up.

<!-- Add a screenshot or GIF of the Streamlit app here: docs/demo.gif -->

## How it works

```mermaid
flowchart LR
    subgraph Indexing
        A[PDF / TXT / MD] --> B[Extract text<br/>per page]
        B --> C[Recursive chunking<br/>300 chars, 45 overlap]
        C --> D[Embeddings<br/>all-MiniLM-L6-v2]
        D --> E[(FAISS<br/>IndexFlatIP)]
    end
    subgraph Question answering
        Q[Question + chat history] --> R[Condense to<br/>standalone question]
        R --> S[Top-k search]
        E --> S
        S --> T{Any chunk above<br/>min relevance?}
        T -- no --> U[Refuse:<br/>no LLM call]
        T -- yes --> V[Grounded prompt<br/>numbered passages]
        V --> W[LLM answer<br/>with citations]
    end
```

### Key design decisions
- **Two layers against hallucination.** First, a relevance gate: if no chunk reaches the minimum cosine similarity, the system refuses without calling the LLM at all. Second, a grounded prompt: the model may use only the numbered passages, must cite them, and must reply with a fixed "I don't know" sentence when the answer isn't there, which the code detects.
- **Conversational follow-ups.** Questions like "who created it?" are rewritten into standalone questions using the chat history before searching, so retrieval doesn't lose context.
- **Cosine similarity you can reason about.** Embeddings are L2-normalized and stored in an inner-product FAISS index, so every score is a cosine similarity between -1 and 1 and the relevance threshold has a clear meaning.
- **Chunking chosen by measurement.** Chunk size and overlap were picked from the retrieval evaluation below, not guessed.
- **Page-level citations.** PDFs are read page by page, so each source shows the file name and page number.

## Evaluation

Both scripts use [SQuAD v2](https://huggingface.co/datasets/rajpurkar/squad_v2): **500 Wikipedia passages** are indexed, and questions are asked against the whole index.

### Retrieval: which chunk size finds the answer?

500 questions, one per passage. A hit means a retrieved chunk contains the correct answer text.

| Chunk size / overlap | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR | Context chars sent (k=3) |
|---|---|---|---|---|---|---|
| 200 / 30 | 2968 | 66.2% | 84.6% | 90.0% | 0.756 | 417 |
| **300 / 45 (default)** | 1945 | 71.8% | **90.0%** | **93.2%** | **0.809** | 621 |
| 500 / 75 | 1184 | **72.6%** | 88.8% | 92.6% | 0.806 | 1016 |
| 800 / 120 | 715 | 69.6% | 86.4% | 91.4% | 0.783 | 1686 |

300 and 500 characters score almost the same, but 300 sends about 40% less text to the LLM, so it is the default.

### Answers: does grounding reduce hallucination?

40 questions, half of them unanswerable from their passage. The baseline uses the same index and LLM with a plain "answer using the context" prompt and no relevance gate.

| System | Unanswerable: answered anyway | Answerable: correct | Answerable: wrongly refused |
|---|---|---|---|
| Plain prompt | 85% (17/20) | 75% (15/20) | 5% (1/20) |
| **Grounded pipeline** | **35% (7/20)** | 60% (12/20) | 25% (5/20) |

The grounded pipeline answered far fewer questions it should have refused, but it is also more cautious: it refused 5 questions that had an answer. That trade-off suits document Q&A, where a wrong answer costs more than "I don't know".

This is a small sample (20 questions of each kind), so treat it as an indication, not a precise benchmark. Scoring is automatic: exact answer matching and refusal phrases. Every raw answer is in [`eval/answer_records_results.json`](eval/answer_records_results.json).

Reproduce with:

```bash
python -m eval.evaluate_retrieval --docs 500                   # no API key needed
python -m eval.evaluate_answers --docs 500 --questions 40      # needs GROQ_API_KEY
```

Or run the **Evaluation** workflow from the Actions tab.

## Tech stack
- **RAG:** LangChain, FAISS, sentence-transformers (`all-MiniLM-L6-v2`), pypdf
- **LLM:** Groq (`openai/gpt-oss-20b`), switchable with `LLM_MODEL`
- **UI:** Streamlit chat interface
- **Quality:** pytest, Ruff, GitHub Actions CI, a reproducible evaluation workflow, Docker

## Run locally

```bash
git clone https://github.com/Vivek-katariya97/RAG-Based-Document-Question-Answering-System.git
cd RAG-Based-Document-Question-Answering-System

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

cp .env.example .env               # then add your GROQ_API_KEY
streamlit run app.py
```

Upload files in the sidebar, click **Build index**, then ask questions. `sample_docs/` has two small files to try.

### With Docker

```bash
docker build -t rag-qa .
docker run -p 8501:8501 -e GROQ_API_KEY=your_key rag-qa
```

Open http://localhost:8501. The container reads `PORT` if set, so it can be deployed as-is on Render or Railway.

### Configuration

All settings have sensible defaults and can be changed with environment variables (see `.env.example`) or the sidebar:

| Variable | Default | Meaning |
|---|---|---|
| `CHUNK_SIZE` | 300 | Characters per chunk |
| `CHUNK_OVERLAP` | 45 | Characters shared between neighbouring chunks |
| `TOP_K` | 4 | Chunks retrieved per question |
| `MIN_RELEVANCE` | 0.3 | Minimum cosine similarity for a chunk to be used |
| `LLM_MODEL` | `openai/gpt-oss-20b` | Groq model |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check .
```

The tests use a small keyword-based embedding and a fake LLM, so they run in about a second with no downloads or API keys. They cover PDF page extraction, chunking, ranking, the relevance gate, LLM refusals, follow-up question rewriting and the FAISS index itself.

## Project structure

```
├── app.py                    # Streamlit chat UI
├── rag_qa/
│   ├── config.py             # settings with env overrides
│   ├── ingest.py             # PDF/text loading and chunking
│   ├── vectorstore.py        # embeddings and FAISS index
│   ├── pipeline.py           # condense -> retrieve -> gate -> grounded answer
│   └── llm.py                # Groq chat model
├── eval/
│   ├── evaluate_retrieval.py # chunking sweep, hit@k and MRR
│   └── evaluate_answers.py   # accuracy and refusal on unanswerable questions
├── tests/
├── sample_docs/
├── Dockerfile
└── .github/workflows/        # CI and evaluation
```

## Limitations
- Scanned PDFs (images without a text layer) are skipped; there is no OCR.
- The index lives in memory for the session and is rebuilt when files change.
- Refusal detection relies on the model using the exact "I don't know" sentence it is told to use.

## Roadmap
- [ ] Reduce wrong refusals (tune the relevance threshold and prompt on a larger question set)
- [ ] Hybrid search (BM25 + vectors) and a cross-encoder reranker
- [ ] Persist the FAISS index to disk between sessions
- [ ] OCR for scanned PDFs
- [ ] Stream answers token by token

## License
MIT
