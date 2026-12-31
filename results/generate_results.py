"""Score each retrieval stage on data/test_queries.json. No API key or LLM calls needed.

Run from the repo root: python -m results.generate_results
"""

import json
from pathlib import Path
from types import SimpleNamespace

from src.config import get_config
from src.evaluator import Evaluator
from src.fusion import RankFusion
from src.rag import AdvancedRAG

OUT = Path(__file__).parent / "retrieval_results.json"


def main() -> None:
    config = get_config()
    config["api_key"] = "unused"   # the client is built but never called
    k = config["eval_k"]
    all_queries = json.loads(Path(config["test_queries_path"]).read_text(encoding="utf-8"))
    # An empty label means the corpus has no answer, so there is nothing to retrieve.
    queries = [q for q in all_queries if q["relevant_doc_ids"]]
    rag = AdvancedRAG(config)
    if not all(0 <= i < len(rag.document_store) for q in queries for i in q["relevant_doc_ids"]):
        raise ValueError("a query is labelled with a document that does not exist")

    def dense(q, n=k):
        return rag.dense_retriever.retrieve(q, k=n)

    def bm25(q, n=k):
        return rag.sparse_retriever.retrieve(q, k=n)

    def hybrid(q):
        return RankFusion.reciprocal_rank_fusion(
            dense(q, rag.dense_k), bm25(q, rag.sparse_k), k=rag.rrf_k)[:k]

    systems = {
        "dense": dense,
        "bm25": bm25,
        "hybrid": hybrid,
        "hybrid_rerank": lambda q: rag.retrieve_and_rerank(q, k_final=k),
    }

    evaluator, scored, misses = Evaluator(), {}, {}
    for name, retrieve in systems.items():
        ranked = {q["query"]: [i for i, _ in retrieve(q["query"])] for q in queries}
        scored[name] = evaluator.evaluate_system(
            SimpleNamespace(query=lambda q: {"retrieved_doc_ids": ranked[q]}),
            queries, k=k, measure_latency=False, keep_raw=True)
        if scored[name]["errors"]:
            raise RuntimeError(f"{name}: {scored[name]['errors']}")
        misses[name] = [
            {"id": q["id"], "query": q["query"], "relevant": q["relevant_doc_ids"],
             "retrieved": ranked[q["query"]]}
            for q in queries if not set(ranked[q["query"]]) & set(q["relevant_doc_ids"])
        ]

    report = {
        "queries_scored": len(queries),
        "queries_without_an_answer_in_corpus": [q["id"] for q in all_queries if not q["relevant_doc_ids"]],
        "documents": len(rag.document_store),
        # Most queries have one relevant document, so precision@k cannot reach 1.
        f"max_possible_precision@{k}":
            sum(min(k, len(q["relevant_doc_ids"])) for q in queries) / (k * len(queries)),
        "systems": {
            name: {
                **{m: round(v["mean"], 4) for m, v in s["retrieval"].items()},
                "ndcg_p_value_vs_dense": None if name == "dense" else
                    evaluator.significance_test(scored["dense"], s)["tests"][f"ndcg@{k}"]["p_value"],
                "ndcg_by_category": {
                    c: round(sum(v) / len(v), 4)
                    for c in sorted({q["category"] for q in queries})
                    for v in [[n for n, q in zip(s["_raw"]["ndcg"], queries) if q["category"] == c]]
                },
                "misses": misses[name],
            }
            for name, s in scored.items()
        },
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n{'system':<15}{'NDCG':>8}{'MRR':>8}{'P':>8}{'Recall':>8}{'misses':>8}   p vs dense")
    for name, s in report["systems"].items():
        p = s["ndcg_p_value_vs_dense"]
        print(f"{name:<15}" + "".join(f"{s[f'{m}@{k}']:>8.3f}" for m in ("ndcg", "mrr", "precision", "recall"))
              + f"{len(s['misses']):>8}   " + ("-" if p is None else f"{p:.4f}"))


if __name__ == "__main__":
    main()
