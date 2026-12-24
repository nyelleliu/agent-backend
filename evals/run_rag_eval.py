"""Run the RAG retrieval evaluation against a real Chroma collection.

Usage:
    python evals/run_rag_eval.py --output-dir /tmp/rag-eval-run1
    python evals/run_rag_eval.py --output-dir /tmp/rag-eval-run2 --top-k 5

The --output-dir path must be outside the repository and must not exist yet.
"""

import argparse
import hashlib
import json
import os
import sys
import tarfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)

from app.rag.evaluation import evaluate, load_cases, load_jsonl, validate_dataset
from app.rag.ingest import ingest_document
from app.permissions.checker import PermissionChecker
from app.rag.reranker import HeuristicReranker
from app.rag.retriever import RetrievedChunk, Retriever


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(BASE_DIR, "corpus.jsonl")
CASES_PATH = os.path.join(BASE_DIR, "rag_cases.jsonl")
COLLECTION_NAME = "rag_eval_docs"
CANDIDATE_K = 10
OFFLINE_MODEL_FILES = (
    "config.json",
    "model.onnx",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.txt",
)


class OfflineEmbeddingDownloadBlocked(RuntimeError):
    """Raised if Chroma attempts to download its default embedding model."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_offline_model_cache(embedding_class) -> Path:
    cache_root = Path(embedding_class.DOWNLOAD_PATH)
    extracted = cache_root / embedding_class.EXTRACTED_FOLDER_NAME
    missing = [name for name in OFFLINE_MODEL_FILES if not (extracted / name).is_file()]
    if missing:
        raise RuntimeError(
            "offline Chroma evaluation stopped: cached embedding files are missing: "
            + ", ".join(missing)
        )

    archive = cache_root / embedding_class.ARCHIVE_FILENAME
    if not archive.is_file():
        raise RuntimeError("offline Chroma evaluation stopped: cached model archive is missing")
    expected_hash = embedding_class._MODEL_SHA256.lower()
    if _sha256_file(archive) != expected_hash:
        raise RuntimeError(
            "offline Chroma evaluation stopped: cached model archive SHA256 does not match "
            "the ChromaDB 1.5.9 source"
        )

    try:
        with tarfile.open(archive, mode="r:gz") as tar:
            members = {
                Path(member.name).name: member
                for member in tar.getmembers()
                if member.isfile() and member.name.startswith("onnx/")
            }
            for name in OFFLINE_MODEL_FILES:
                member = members.get(name)
                cached_file = extracted / name
                if member is None:
                    raise RuntimeError(f"cached model archive is missing {name}")
                stream = tar.extractfile(member)
                if stream is None:
                    raise RuntimeError(f"cached model archive cannot read {name}")
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
                if digest.hexdigest() != _sha256_file(cached_file):
                    raise RuntimeError(f"cached embedding file does not match archive: {name}")
    except (OSError, tarfile.TarError) as exc:
        raise RuntimeError("offline Chroma evaluation stopped: cached model archive is unreadable") from exc

    return cache_root


def _block_embedding_download(embedding_class) -> None:
    """Block ONNXMiniLM_L6_V2's confirmed HTTP download entry point."""
    def blocked_download(self, url, fname, chunk_size=1024):
        raise OfflineEmbeddingDownloadBlocked(
            "offline Chroma evaluation blocked an attempt to download the default embedding model"
        )

    embedding_class._download = blocked_download


def _enable_offline_mode():
    # Chroma Settings reads this field from the process environment when imported.
    os.environ["ANONYMIZED_TELEMETRY"] = "False"

    import chromadb
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

    cache_root = _validate_offline_model_cache(ONNXMiniLM_L6_V2)
    _block_embedding_download(ONNXMiniLM_L6_V2)
    return chromadb, cache_root


def build_collection(path: str):
    import chromadb

    client = chromadb.PersistentClient(path=path)

    return client.get_or_create_collection(name=COLLECTION_NAME)


def ingest_corpus(collection, corpus_path: str = CORPUS_PATH) -> int:
    documents = load_jsonl(corpus_path)
    runtime_to_eval_id = {}

    for document in documents:
        ingested = ingest_document(
            collection,
            document["text"],
            permission=document["permission"],
            title=document["title"],
            source="eval",
        )
        runtime_to_eval_id[ingested["doc_id"]] = document["doc_id"]

    return len(documents), runtime_to_eval_id


def build_runners(collection, runtime_to_eval_id, top_k: int):
    retriever = Retriever(collection, n_results=CANDIDATE_K)
    reranker = HeuristicReranker()
    permissions = PermissionChecker.DOCUMENT_PERMISSIONS

    def finish(case, candidates):
        ranked = reranker.rerank(case.query, candidates[:CANDIDATE_K], top_k=top_k)
        return [
            replace(chunk, metadata={**(chunk.metadata or {}), "doc_id": runtime_to_eval_id.get((chunk.metadata or {}).get("doc_id"), "")})
            for chunk in ranked
        ]

    def vector_only(case):
        allowed = permissions.get(case.role, {"public"})
        rows = retriever._vector_query(case.query.strip(), sorted(allowed))
        rows.sort(key=lambda row: row["score"], reverse=True)
        candidates = [RetrievedChunk(**row) for row in rows[:CANDIDATE_K]]
        return finish(case, candidates)

    def hybrid(case):
        allowed = permissions.get(case.role, {"public"})
        candidates = retriever.retrieve(case.query, allowed, top_k=CANDIDATE_K)
        return finish(case, candidates)

    return vector_only, hybrid


def compare(vector_report, hybrid_report):
    metric_fields = ("hit_rate", "recall_at_k", "mrr", "no_result_rate")
    result = {
        "evaluation_scope": "exploratory_offline_comparison",
        "candidate_limit": CANDIDATE_K,
        "reranker": "HeuristicReranker (same weights and implementation)",
        "ranking_steps": "vector-only: vector query; hybrid: vector plus keyword retrieval; each capped at candidate_limit, then the same HeuristicReranker, then top_k",
        "vector_only": vector_report,
        "hybrid": hybrid_report,
        "deltas_hybrid_minus_vector": {},
    }
    for field in metric_fields:
        result["deltas_hybrid_minus_vector"][field] = round(hybrid_report[field] - vector_report[field], 4)
    for field in ("permission_leaks", "permission_leak_cases", "unauthorized_documents", "no_answer_unexpected_documents"):
        result["deltas_hybrid_minus_vector"][field] = hybrid_report[field] - vector_report[field]
    return result


def print_report(report: dict) -> None:
    print(
        f"{'result':<8} {'case':<28} {'rank':<5} {'recall':<7} "
        f"{'retrieved'}"
    )
    print("-" * 100)

    for result in report["results"]:
        if result["leaks"]:
            status = "LEAK"
        elif result["rank"] is None:
            status = "MISS" if result["relevant_titles"] else "SKIP"
        else:
            status = "HIT"

        print(
            f"{status:<8} {result['name']:<28} "
            f"{str(result['rank'] or '-'):<5} "
            f"{result['recall']:<7} "
            f"{', '.join(result['retrieved_titles']) or '-'}"
        )

        for leak in result["leaks"]:
            print(f"{'':<8} ! {leak}")

    print("-" * 100)
    print(
        f"cases={report['cases']} "
        f"top_k={report['top_k']} "
        f"hit_rate={report['hit_rate']} "
        f"recall@{report['top_k']}={report['recall_at_k']} "
        f"mrr={report['mrr']} "
        f"no_result_rate={report['no_result_rate']} "
        f"permission_leaks={report['permission_leaks']}"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG retrieval quality and permission safety.",
    )
    parser.add_argument(
        "--path",
        default=None,
        help="Chroma persistence path, defaults to a temporary directory",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of sources returned to the LLM (default: 3)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the raw report as JSON",
    )
    parser.add_argument("--output-dir", required=True, help="new, non-existing directory outside the repository")
    parser.add_argument(
        "--offline",
        action="store_true",
        help=(
            "fail closed on incomplete/mismatched Chroma 1.5.9 embedding cache, "
            "block its reviewed download entry point, and disable anonymized telemetry; "
            "this does not provide operating-system-level network isolation"
        ),
    )
    args = parser.parse_args(argv)

    offline_cache = None
    if args.offline:
        try:
            _chromadb, offline_cache = _enable_offline_mode()
        except Exception as exc:
            parser.error(str(exc))

    output_dir = os.path.abspath(args.output_dir)
    repo_root = os.path.dirname(BASE_DIR)
    try:
        inside_repo = os.path.commonpath([output_dir, repo_root]) == repo_root
    except ValueError:
        inside_repo = False
    if inside_repo:
        parser.error("--output-dir must be outside the repository")
    if os.path.exists(output_dir):
        parser.error("--output-dir already exists; refusing to overwrite")
    os.makedirs(output_dir)
    path = args.path or os.path.join(output_dir, "chroma")
    if os.path.exists(path):
        parser.error("Chroma path already exists; refusing to reuse existing data")

    collection = build_collection(path)
    document_count, runtime_to_eval_id = ingest_corpus(collection)
    cases = load_cases(CASES_PATH)
    corpus = load_jsonl(CORPUS_PATH)
    dataset_summary = validate_dataset(corpus, cases)
    vector_runner, hybrid_runner = build_runners(collection, runtime_to_eval_id, args.top_k)
    vector_report = evaluate(vector_runner, cases, top_k=args.top_k)
    hybrid_report = evaluate(hybrid_runner, cases, top_k=args.top_k)
    report = compare(vector_report, hybrid_report)
    report["corpus_documents"] = document_count
    report["cases_total"] = len(cases)
    report["dataset"] = dataset_summary
    report["scoring_policy"] = "only case_type=scored enters Recall@K and MRR; negative-case safety counts are reported separately"
    if args.offline:
        report["offline_protection"] = {
            "enabled": True,
            "embedding_cache": str(offline_cache),
            "telemetry": "disabled with ANONYMIZED_TELEMETRY=False before Chroma import",
            "download_guard": "ChromaDB 1.5.9 ONNXMiniLM_L6_V2._download blocked",
            "network_boundary": "blocks the reviewed Chroma model download and disables Chroma anonymized telemetry; does not claim OS-level network isolation",
        }
    report_path = os.path.join(output_dir, "comparison.json")
    with open(report_path, "x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(f"corpus documents: {document_count}")
    if args.offline:
        print(
            "offline protection: reviewed Chroma model download blocked and "
            "anonymized telemetry disabled; no OS-level network isolation is claimed"
        )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"report_file: {report_path}")

    return 1 if vector_report["permission_leaks"] or hybrid_report["permission_leaks"] else 0


if __name__ == "__main__":
    sys.exit(main())
