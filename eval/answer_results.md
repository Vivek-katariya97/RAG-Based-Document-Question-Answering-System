## Answers: 40 SQuAD v2 questions (20 answerable, 20 unanswerable) over 500 passages

LLM: `openai/gpt-oss-20b` · chunk 300/45 · top-k 4 · min relevance 0.3

| System | Unanswerable: answered anyway | Unanswerable: refused | Answerable: correct | Answerable: wrongly refused |
|---|---|---|---|---|
| naive | 85% (17/20) | 15% (3/20) | 75% (15/20) | 5% (1/20) |
| grounded | 35% (7/20) | 65% (13/20) | 60% (12/20) | 25% (5/20) |
