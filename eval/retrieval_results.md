## Retrieval: 500 passages, 500 questions

Embedding model: `sentence-transformers/all-MiniLM-L6-v2` · index: FAISS IndexFlatIP (cosine)

| Chunk size / overlap | Chunks | Answer hit@1 | Answer hit@3 | Answer hit@5 | MRR | Context chars sent (k=3) |
|---|---|---|---|---|---|---|
| 200 / 30 | 2968 | 66.2% | 84.6% | 90.0% | 0.756 | 417 |
| 300 / 45 | 1945 | 71.8% | 90.0% | 93.2% | 0.809 | 621 |
| 500 / 75 | 1184 | 72.6% | 88.8% | 92.6% | 0.806 | 1016 |
| 800 / 120 | 715 | 69.6% | 86.4% | 91.4% | 0.783 | 1686 |
