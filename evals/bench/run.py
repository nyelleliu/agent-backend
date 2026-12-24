"""检索消融对比。用法：python evals/bench/run.py --models default BAAI/bge-small-zh-v1.5"""
import argparse, os, shutil, statistics, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import chromadb

from app.permissions.checker import PermissionChecker
from app.rag.embedding import open_collection
from app.rag.evaluation import EvalCase, evaluate
from app.rag.ingest import ingest_document
from app.rag.reranker import HeuristicReranker
from app.rag.retriever import Retriever
from evals.bench.data import BLOCKED, DOCS


class VectorOnly(Retriever):
    def _keyword_query(self, query, permissions):
        return []


class KeywordOnly(Retriever):
    def _vector_query(self, query, permissions):
        return []


CONFIGS = {
    "仅关键词": (KeywordOnly, False),
    "仅向量": (VectorOnly, False),
    "混合": (Retriever, False),
    "混合+重排": (Retriever, True),
}


def cases():
    role_for = {"public": "employee", "employee": "employee", "finance": "finance", "admin": "admin"}
    out = []
    for title, perm, _, questions in DOCS:
        for i, q in enumerate(questions):
            out.append(EvalCase.from_dict({"name": f"{title}-{i}", "query": q, "role": role_for[perm], "relevant_titles": [title]}))
    for i, (q, role, title) in enumerate(BLOCKED):
        out.append(EvalCase.from_dict({"name": f"blocked-{i}", "query": q, "role": role, "relevant_titles": [], "forbidden_titles": [title], "case_type": "permission_restricted"}))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["default", "BAAI/bge-small-zh-v1.5"])
    args = parser.parse_args()
    checker, reranker, all_cases = PermissionChecker(), HeuristicReranker(), cases()
    rows = ["| 向量模型 | 检索方式 | Recall@1 | Recall@3 | MRR | 越权泄露 | 平均耗时ms |", "|---|---|---|---|---|---|---|"]

    for model in args.models:
        path = tempfile.mkdtemp()
        try:
            collection = open_collection(chromadb.PersistentClient(path=path), "bench", "" if model == "default" else model)
            for title, perm, text, _ in DOCS:
                ingest_document(collection, text, permission=perm, title=title, source="bench")
            for label, (cls, rerank) in CONFIGS.items():
                retriever, times = cls(collection, n_results=10), []

                def runner(case):
                    start = time.perf_counter()
                    allowed = checker.DOCUMENT_PERMISSIONS.get(case.role, {"public"})
                    found = retriever.retrieve(case.query, allowed, top_k=10 if rerank else 3)
                    if rerank:
                        found = reranker.rerank(case.query, found, top_k=3)
                    times.append((time.perf_counter() - start) * 1000)
                    return found

                top1 = evaluate(runner, all_cases, top_k=1)
                times.clear()
                top3 = evaluate(runner, all_cases, top_k=3)
                rows.append(f"| {model} | {label} | {top1['recall_at_k']:.1%} | {top3['recall_at_k']:.1%} | {top3['mrr']:.3f} | {top3['permission_leaks']} | {statistics.mean(times):.1f} |")
        finally:
            shutil.rmtree(path, ignore_errors=True)

    report = f"问题数 {len(all_cases)}，文档数 {len(DOCS)}（模拟数据）\n\n" + "\n".join(rows) + "\n"
    print(report)
    with open(os.path.join(os.path.dirname(__file__), "result.md"), "w", encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    main()
