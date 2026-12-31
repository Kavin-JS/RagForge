<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/hero.svg">
    <img src=".github/readme/light/hero.svg" alt="RagForge: Two retrievers, one reranker, answers worth measuring." width="100%">
  </picture>
</p>

I built RagForge, a Retrieval-Augmented Generation pipeline: hybrid dense/sparse retrieval, cross-encoder reranking, hierarchical summarisation, adaptive routing, and a full evaluation suite.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/stats.svg">
    <img src=".github/readme/light/stats.svg" alt="206 documents; 200 evaluation queries; 120 test functions; 40 → 5 candidates reranked" width="100%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/card-1.svg">
    <img src=".github/readme/light/card-1.svg" alt="Hybrid retrieval: FAISS embeddings and BM25 keywords, fused with reciprocal rank fusion." width="49%">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/card-2.svg">
    <img src=".github/readme/light/card-2.svg" alt="Adaptive routing: Simple questions skip retrieval and go straight to the model." width="49%">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/card-3.svg">
    <img src=".github/readme/light/card-3.svg" alt="Summarise to fit: Context over the token budget is condensed level by level, in parallel." width="49%">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/card-4.svg">
    <img src=".github/readme/light/card-4.svg" alt="Built-in evaluation: NDCG, MRR, precision, recall and MAP, with a paired t-test." width="49%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/flow.svg">
    <img src=".github/readme/light/flow.svg" alt="The full pipeline: Query, then Cache?, then Dense + BM25, then RRF, then Rerank, then LLM" width="100%">
  </picture>
</p>

<p align="center">
  <img src="docs/demo.png" alt="Terminal output: AdvancedRAG and BasicRAG each answer a question about Reciprocal Rank Fusion from five retrieved documents" width="85%">
</p>

<p align="center"><sub>First question from a real run of <code>examples/simple_query.py</code>, answered through NVIDIA's API.</sub></p>

<a id="architecture"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-01.svg">
    <img src=".github/readme/light/h-01.svg" alt="Architecture" width="100%">
  </picture>
</p>

```
Query
  │
  ├─ Cache hit? ──────────────────────────────────► Return cached answer
  │
  ├─ Plain sum or greeting? ─────────────────────► Direct LLM generation
  │
  └─ Full pipeline:
       Dense retrieval (FAISS + all-MiniLM-L6-v2)
     + Sparse retrieval (BM25Okapi)
       │
       └─ Reciprocal Rank Fusion
            │
            └─ Cross-encoder reranking (ms-marco-MiniLM-L-6-v2)
                 │
                 └─ Hierarchical summarisation (async, if over token budget)
                      │
                      └─ LLM generation
                           │
                           └─ Cache write ► Return answer
```

### Component map

| Module | Role |
|---|---|
| `rag.py` | `AdvancedRAG` pipeline orchestrator + `BasicRAG` baseline |
| `dense_retrieval.py` | FAISS L2 index, sentence-transformer embeddings, save/load |
| `sparse_retrieval.py` | BM25Okapi keyword retrieval |
| `fusion.py` | RRF + weighted score fusion |
| `reranker.py` | Cross-encoder pairwise scoring |
| `adaptive.py` | Lets sums and greetings skip retrieval + optional LLM YES/NO router |
| `summarizer.py` | Async parallel hierarchical summarisation |
| `cache.py` | MD5-keyed TTL cache with injectable clock and max-size eviction |
| `llm.py` | NVIDIA API endpoint, default model and request format |
| `token_counter.py` | Real API token tracking (immutable rate table) |
| `evaluator.py` | NDCG, MRR, P@k, R@k, MAP, significance testing (paired t-test) |
| `config.py` | Single config dict — every key consumed, no dead keys |
| `logger_setup.py` | Loguru dual-sink (stderr + rotating file), idempotent |
| `retry.py` | `@with_retry` — full-jitter exponential backoff |

<a id="requirements"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-02.svg">
    <img src=".github/readme/light/h-02.svg" alt="Requirements" width="100%">
  </picture>
</p>

- Python 3.10+
- A free NVIDIA API key from [build.nvidia.com](https://build.nvidia.com), set as the `LLM_API_KEY` environment variable
- ~2 GB RAM for the embedding + reranker models (CPU-only)
- ~500 MB disk for model weights (downloaded on first run)

<a id="quick-start-linux--cachyos--arch"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-03.svg">
    <img src=".github/readme/light/h-03.svg" alt="Quick start (Linux — CachyOS / Arch)" width="100%">
  </picture>
</p>

```bash
# 1. Clone and enter the project
git clone https://github.com/Kavin-JS/RagForge.git
cd RagForge

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set your NVIDIA API key
export LLM_API_KEY="your-key"

# 5. Run the demo
python -m examples.simple_query
```

<a id="installation"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-04.svg">
    <img src=".github/readme/light/h-04.svg" alt="Installation" width="100%">
  </picture>
</p>

```bash
pip install -r requirements.txt
```

Core dependencies (the LLM client is in `requirements.txt` too):

```
sentence-transformers>=2.6 # Dense embeddings + cross-encoder
faiss-cpu                  # Vector index (CPU build)
rank-bm25                  # BM25 sparse retrieval
scipy                      # Significance testing (paired t-test)
loguru                     # Structured logging
numpy
```

> **GPU acceleration (optional):** swap `faiss-cpu` for `faiss-gpu` and ensure your CUDA toolkit matches. On CachyOS with an NVIDIA card: `paru -S cuda` then `pip install faiss-gpu`.

<a id="usage"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-05.svg">
    <img src=".github/readme/light/h-05.svg" alt="Usage" width="100%">
  </picture>
</p>

### Programmatic

```python
from src import get_config, get_rag_classes, setup_logging

setup_logging(level="INFO")

config = get_config()
config["api_key"] = "your-key"    # or set LLM_API_KEY env var

AdvancedRAG, BasicRAG = get_rag_classes()
rag = AdvancedRAG(config)

result = rag.query("How does Reciprocal Rank Fusion work?")
print(result["answer"])
print(result["source"])          # retrieval_generation | direct_generation | cache

# Session diagnostics
stats = rag.session_stats()
print(stats["api_latency"])      # p50/p95/p99 (real queries only, not cache hits)
print(stats["tokens"])           # actual API token spend
```

### FAISS index persistence (fast cold start)

```python
# First run — encode + save
rag.dense_retriever.build_index(docs, index_dir=".cache/faiss")

# Subsequent runs — load in milliseconds
from src.dense_retrieval import DenseRetrieval
dr = DenseRetrieval()
dr.load(".cache/faiss")
```

### Custom retrieval + generation

```python
# retrieve_and_rerank is public — use your own prompt logic
retrieved = rag.retrieve_and_rerank("my query", k_final=10)
doc_ids   = [idx for idx, _ in retrieved]
docs      = [rag.document_store.documents[i] for i in doc_ids]
answer    = rag.generate_with_context("my query", "\n\n".join(docs))
```

<a id="running-tests"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-06.svg">
    <img src=".github/readme/light/h-06.svg" alt="Running tests" width="100%">
  </picture>
</p>

```bash
# All tests except those requiring FAISS (no model download needed)
python -m pytest tests/ --ignore=tests/test_retrieval.py -v

# Full suite (requires faiss-cpu + sentence-transformers installed)
python -m pytest tests/ -v
```

<a id="configuration"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-07.svg">
    <img src=".github/readme/light/h-07.svg" alt="Configuration" width="100%">
  </picture>
</p>

All options live in `src/config.py`. Override per-session:

```python
config = get_config()
config["dense_k"]             = 30      # more dense candidates
config["complexity_threshold"] = 0.3    # let more short questions skip retrieval
config["cache_max_size"]      = 500     # cap in-memory cache entries
config["cache_ttl_hours"]     = 48      # longer TTL
config["summarize_levels"]    = 3       # deeper summarisation
config["eval_k"]              = 10      # NDCG@10 instead of @5
```

Override paths via environment variables (useful in Docker / CI):

```bash
export RAG_DOCUMENTS_PATH=/data/my_corpus.json
export RAG_TEST_QUERIES_PATH=/data/my_queries.json
```

<a id="project-layout"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-08.svg">
    <img src=".github/readme/light/h-08.svg" alt="Project layout" width="100%">
  </picture>
</p>

```
advanced-rag/
├── src/
│   ├── __init__.py          # Public API: CONFIG, get_config, Evaluator, setup_logging
│   ├── config.py
│   ├── rag.py               # AdvancedRAG + BasicRAG
│   ├── dense_retrieval.py
│   ├── sparse_retrieval.py
│   ├── fusion.py
│   ├── reranker.py
│   ├── llm.py               # NVIDIA API endpoint and default model
│   ├── adaptive.py
│   ├── summarizer.py
│   ├── cache.py
│   ├── token_counter.py
│   ├── evaluator.py
│   ├── logger_setup.py
│   └── retry.py
├── data/
│   ├── documents.json       # 206-document corpus (10 technical domains)
│   └── test_queries.json    # 200 evaluation queries (5 categories)
├── tests/
│   ├── test_fusion.py
│   ├── test_rag.py
│   ├── test_llm.py
│   ├── test_fixes_r3.py
│   └── test_retrieval.py    # requires faiss + sentence-transformers
├── examples/
│   └── simple_query.py
├── results/
│   ├── generate_results.py  # scores each retrieval stage, no API key needed
│   └── retrieval_results.json
├── logs/                    # created on first run
├── requirements.txt
├── setup.sh
└── setup.py
```

<a id="data-format"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-09.svg">
    <img src=".github/readme/light/h-09.svg" alt="Data format" width="100%">
  </picture>
</p>

**documents.json**
```json
[
  {
    "id": 0,
    "text": "Your document text here.",
    "source": "my-source",
    "category": "technical"
  }
]
```

**test_queries.json**
```json
[
  {
    "id": 1,
    "query": "How does BM25 work?",
    "relevant_doc_ids": [11],
    "expected_answer_keywords": ["term frequency", "normalisation"],
    "category": "technical"
  }
]
```

<a id="evaluation-metrics"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-10.svg">
    <img src=".github/readme/light/h-10.svg" alt="Evaluation metrics" width="100%">
  </picture>
</p>

| Metric | Description |
|---|---|
| NDCG@k | Normalised Discounted Cumulative Gain — position-weighted relevance |
| MRR@k | Mean Reciprocal Rank — rank of first relevant document |
| Precision@k | Fraction of retrieved docs that are relevant |
| Recall@k | Fraction of relevant docs that were retrieved |
| MAP@k | Mean Average Precision — area under P-R curve |
| Keyword accuracy | Fraction of expected keywords found (whole-word match) |

Significance: paired two-tailed t-test (`scipy.stats.ttest_rel`) at α=0.05 on per-query NDCG scores.

### Measured retrieval results

| Retrieval | NDCG@5 | MRR@5 | Precision@5 | Recall@5 | Nothing relevant in top 5 |
|---|---|---|---|---|---|
| Dense only | 0.922 | 0.923 | 0.203 | 0.953 | 6 of 198 |
| BM25 only | 0.597 | 0.570 | 0.141 | 0.689 | 60 of 198 |
| Hybrid (RRF), no reranker | 0.805 | 0.775 | 0.196 | 0.923 | 11 of 198 |
| **Hybrid + reranker (AdvancedRAG)** | **0.942** | **0.935** | **0.205** | **0.976** | **2 of 198** |

- **The full pipeline's lead over dense-only is not statistically significant** (NDCG@5, p = 0.13). It scores highest and misses fewer questions, but this set is too small or too easy to prove it.
- **Fusion without the reranker is significantly worse than dense-only** (p < 0.001), because BM25 is weak on this corpus.
- **Vague questions are the weak spot:** on the `ambiguous` category the full pipeline scores 0.346 NDCG@5, against 0.580 for dense-only.
- **Precision@5 cannot exceed 0.222 here,** because most questions have only one relevant document.

These numbers cover retrieval on a small 206-document corpus, not the quality of generated answers. 198 of the 200 questions are scored; the other two have no answer in the corpus. The relevance labels were corrected by reading the documents after an early run exposed wrong ones, and they have not been independently reviewed.

Reproduce them without an API key. Per-category scores and every miss are saved in [`results/retrieval_results.json`](results/retrieval_results.json):

```bash
python -m results.generate_results
```

<a id="license"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/readme/dark/h-12.svg">
    <img src=".github/readme/light/h-12.svg" alt="License" width="100%">
  </picture>
</p>

MIT

---

<p align="center">
  Query: who made this? Top result after reranking: <a href="https://github.com/Kavin-JS">Kavin J S</a>.<br>
  <a href="https://kavinjs.me">Portfolio</a> · <a href="https://www.linkedin.com/in/kavinjs/">LinkedIn</a> · <a href="https://leetcode.com/u/kavinjs/">LeetCode</a> · <a href="mailto:kavinjs.dev@gmail.com">Email</a>
</p>
