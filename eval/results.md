# RAG evaluation results

Generator: `qwen/qwen3.8-27b` | Judge: `openai/gpt-oss-120b` | Embeddings: `BAAI/bge-small-en-v1.5` | k=3

Golden set: 18 questions (14 answerable, 4 unanswerable) | Run date: 2026-12-04

| Stage | Metric | Value |
|---|---|---|
| Retrieval | Hit@1 / Hit@3 | 0.857 / 1.000 |
| Retrieval | MRR | 0.905 |
| Generation | Faithfulness | 1.000 (14 answers) |
| End to end | Correctness | 92.9% (13 correct, 0 partial, 1 incorrect of 14) |
| End to end | Refusal accuracy | 4/4 |
