# Failure Cluster Analysis

## Bottom 10 Questions

| # | Question (truncated) | Type | F | AR | CP | CR | Avg | Cluster |
|---|---|---|---|---|---|---|---|---|
| 1 | How do different contexts describe OpenAI? | multi_context | 1.00 | 0.46 | 0.38 | 0.60 | 0.61 | C2 |
| 2 | How do different contexts describe OpenAI? | multi_context | 1.00 | 0.46 | 0.38 | 0.65 | 0.62 | C2 |
| 3 | What does the corpus say about OpenAI? | simple | 1.00 | 0.44 | 0.57 | 0.49 | 0.63 | C2 |
| 4 | How do different contexts describe OpenAI? | multi_context | 1.00 | 0.46 | 0.38 | 0.70 | 0.63 | C2 |
| 5 | What is OpenAI known for? | simple | 1.00 | 0.48 | 0.55 | 0.50 | 0.63 | C2 |
| 6 | What does the corpus say about OpenAI? | simple | 1.00 | 0.44 | 0.57 | 0.53 | 0.64 | C2 |
| 7 | What can be inferred about OpenAI from the corpus? | reasoning | 1.00 | 0.42 | 0.75 | 0.38 | 0.64 | C1 |
| 8 | Compare the evidence about OpenAI across the retrieved conte | multi_context | 1.00 | 0.43 | 0.62 | 0.50 | 0.64 | C1 |
| 9 | What is OpenAI known for? | simple | 1.00 | 0.48 | 0.55 | 0.56 | 0.65 | C2 |
| 10 | What is OpenAI known for? | simple | 1.00 | 0.48 | 0.55 | 0.58 | 0.65 | C2 |

## Clusters Identified

### Cluster C1: Multi-hop reasoning gaps
**Pattern:** Multi-context or reasoning questions with low recall.
**Examples:**
- Questions requiring facts from 2+ chunks.
- Questions asking comparisons across events or entities.
**Root cause:** Retriever top_k too small; missing supporting evidence.
**Proposed fix:** Increase `top_k` from 3 to 5 and add a lightweight re-ranker.

### Cluster C2: Off-topic retrieval noise
**Pattern:** Low context precision; retrieved chunks are weakly related.
**Examples:**
- Broad or vague entity questions.
- Queries with ambiguous subjects.
**Root cause:** TF-IDF similarity overweights common terms.
**Proposed fix:** Add semantic embeddings or hybrid search (BM25 + embeddings).

### Cluster C3: Answer relevance drift
**Pattern:** Good contexts but answer relevance is low.
**Examples:**
- Answer focuses on subtopic not asked.
- Overlong responses.
**Root cause:** Generator prompt too verbose.
**Proposed fix:** Add answer length and focus constraints in the prompt.