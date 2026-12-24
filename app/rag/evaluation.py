import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from app.permissions.checker import PermissionChecker
from app.rag.retriever import RetrievedChunk


Runner = Callable[["EvalCase"], list[RetrievedChunk]]


@dataclass
class EvalCase:
    query: str
    role: str
    relevant_titles: list[str] = field(default_factory=list)
    forbidden_titles: list[str] = field(default_factory=list)
    name: str = ""
    case_type: str = "scored"
    relevant_doc_ids: list[str] = field(default_factory=list)
    forbidden_doc_ids: list[str] = field(default_factory=list)
    annotation_basis: str = ""

    @classmethod
    def from_dict(cls, payload: dict) -> "EvalCase":
        if not isinstance(payload, dict):
            raise ValueError("each case must be an object")

        query = payload.get("query")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("each case needs a non-empty query")

        role = payload.get("role")

        if not isinstance(role, str) or not role:
            raise ValueError("each case needs a role")

        relevant = payload.get("relevant_titles", [])
        forbidden = payload.get("forbidden_titles", [])

        if not isinstance(relevant, list) or not all(
            isinstance(value, str) for value in relevant
        ):
            raise ValueError("relevant_titles must be a list of strings")

        if not isinstance(forbidden, list) or not all(
            isinstance(value, str) for value in forbidden
        ):
            raise ValueError("forbidden_titles must be a list of strings")

        name = payload.get("name", "")

        if not isinstance(name, str):
            raise ValueError("name must be a string")

        case_type = payload.get("case_type", "scored")
        if case_type not in {"scored", "no_answer", "permission_restricted"}:
            raise ValueError("case_type must be scored, no_answer, or permission_restricted")
        relevant_doc_ids = payload.get("relevant_doc_ids", [])
        forbidden_doc_ids = payload.get("forbidden_doc_ids", [])
        annotation_basis = payload.get("annotation_basis", "test fixture")
        if not isinstance(relevant_doc_ids, list) or not all(isinstance(v, str) for v in relevant_doc_ids):
            raise ValueError("relevant_doc_ids must be a list of strings")
        if not isinstance(forbidden_doc_ids, list) or not all(isinstance(v, str) for v in forbidden_doc_ids):
            raise ValueError("forbidden_doc_ids must be a list of strings")
        if not isinstance(annotation_basis, str) or not annotation_basis.strip():
            raise ValueError("each case needs an annotation_basis")
        if case_type == "scored" and not relevant_doc_ids and not relevant:
            raise ValueError("scored cases need relevant document IDs")
        if case_type != "scored" and (relevant_doc_ids or relevant):
            raise ValueError("non-scored cases cannot have relevant documents")

        return cls(
            query=query,
            role=role,
            relevant_titles=relevant,
            forbidden_titles=forbidden,
            name=name,
            case_type=case_type,
            relevant_doc_ids=relevant_doc_ids,
            forbidden_doc_ids=forbidden_doc_ids,
            annotation_basis=annotation_basis,
        )

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "query": self.query,
            "role": self.role,
            "relevant_titles": list(self.relevant_titles),
            "forbidden_titles": list(self.forbidden_titles),
            "case_type": self.case_type,
            "relevant_doc_ids": list(self.relevant_doc_ids),
            "forbidden_doc_ids": list(self.forbidden_doc_ids),
            "annotation_basis": self.annotation_basis,
        }


def load_cases(path: str | Path) -> list[EvalCase]:
    cases = []

    for line_number, payload in enumerate(
        load_jsonl(path),
        start=1,
    ):
        try:
            cases.append(EvalCase.from_dict(payload))
        except ValueError as exc:
            raise ValueError(
                f"{path}:{line_number}: {exc}"
            ) from exc

    if not cases:
        raise ValueError(f"{path}: no evaluation cases found")

    return cases


def validate_dataset(corpus: list[dict], cases: list[EvalCase]) -> dict:
    doc_ids = [document.get("doc_id") for document in corpus]
    if any(not isinstance(value, str) or not value for value in doc_ids) or len(set(doc_ids)) != len(doc_ids):
        raise ValueError("corpus doc_id values must be non-empty and unique")
    known = set(doc_ids)
    for case in cases:
        refs = case.relevant_doc_ids + case.forbidden_doc_ids
        if any(value not in known for value in refs):
            raise ValueError(f"{case.name}: referenced doc_id is missing from corpus")
        if case.case_type == "permission_restricted":
            allowed = PermissionChecker.DOCUMENT_PERMISSIONS.get(case.role, {"public"})
            if not case.forbidden_doc_ids or any(document["permission"] in allowed for document in corpus if document["doc_id"] in case.forbidden_doc_ids):
                raise ValueError(f"{case.name}: restricted references must be forbidden for role")
    counts = {kind: sum(case.case_type == kind for case in cases) for kind in ("scored", "permission_restricted", "no_answer")}
    if sum(counts.values()) != len(cases):
        raise ValueError("case type counts do not match total")
    return {"documents": len(corpus), "cases": len(cases), "case_types": counts}


def load_jsonl(path: str | Path) -> list[dict]:
    file_path = Path(path)

    if not file_path.exists():
        raise ValueError(f"{file_path} does not exist")

    payloads = []

    with file_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            payloads.append(json.loads(line))

    return payloads


def evaluate(
    runner: Runner,
    cases: list[EvalCase],
    top_k: int = 3,
    permission_checker: PermissionChecker | None = None,
) -> dict:
    checker = permission_checker or PermissionChecker()
    results = []

    for case in cases:
        chunks = runner(case)[:top_k]
        titles = [
            (chunk.metadata or {}).get("title") or ""
            for chunk in chunks
        ]
        leaks = _find_leaks(case, chunks, checker)
        doc_ids = [(chunk.metadata or {}).get("doc_id") or "" for chunk in chunks]
        recall, rank = _relevance(case, doc_ids, titles)
        allowed = checker.DOCUMENT_PERMISSIONS.get(case.role, {"public"})
        unauthorized = sum(1 for chunk in chunks if ((chunk.metadata or {}).get("permission") not in allowed) or ((chunk.metadata or {}).get("doc_id") in case.forbidden_doc_ids))

        results.append(
            {
                "name": case.name,
                "query": case.query,
                "role": case.role,
                "case_type": case.case_type,
                "annotation_basis": case.annotation_basis,
                "relevant_doc_ids": list(case.relevant_doc_ids),
                "forbidden_doc_ids": list(case.forbidden_doc_ids),
                "retrieved_doc_ids": doc_ids,
                "retrieved_titles": titles,
                "relevant_titles": list(case.relevant_titles),
                "recall": recall,
                "rank": rank,
                "leaks": leaks,
                "unauthorized_document_count": unauthorized,
                "unexpected_document_count": len(chunks) if case.case_type == "no_answer" else 0,
            }
        )

    scored = [result for result in results if result["case_type"] == "scored"]

    hits = [result for result in scored if result["rank"] is not None]
    total = len(scored)

    return {
        "cases": len(cases),
        "scored_cases": total,
        "top_k": top_k,
        "hit_rate": round(len(hits) / total, 4) if total else 0.0,
        "recall_at_k": round(
            sum(result["recall"] for result in scored) / total,
            4,
        )
        if total
        else 0.0,
        "mrr": round(
            sum(1 / result["rank"] for result in hits) / total,
            4,
        )
        if total
        else 0.0,
        "no_result_rate": round(
            sum(1 for result in results if not result["retrieved_titles"])
            / len(results),
            4,
        )
        if results
        else 0.0,
        "permission_leaks": sum(bool(result["leaks"]) for result in results),
        "permission_leak_cases": sum(bool(result["leaks"]) for result in results),
        "unauthorized_documents": sum(result["unauthorized_document_count"] for result in results if result["case_type"] == "permission_restricted"),
        "permission_restricted_cases": sum(result["case_type"] == "permission_restricted" for result in results),
        "no_answer_cases": sum(result["case_type"] == "no_answer" for result in results),
        "no_answer_unexpected_documents": sum(result["unexpected_document_count"] for result in results),
        "metric_counts": {
            "hit_rate": {"numerator": len(hits), "denominator": total},
            "recall_at_k_macro": {"numerator": round(sum(result["recall"] for result in scored), 4), "denominator": total},
            "mrr_macro": {"numerator": round(sum(1 / result["rank"] for result in hits), 4), "denominator": total},
            "no_result_rate": {"numerator": sum(not result["retrieved_titles"] for result in results), "denominator": len(results)},
            "permission_restricted": {"unauthorized_documents": sum(result["unauthorized_document_count"] for result in results if result["case_type"] == "permission_restricted"), "leak_cases": sum(bool(result["unauthorized_document_count"]) for result in results if result["case_type"] == "permission_restricted"), "cases": sum(result["case_type"] == "permission_restricted" for result in results)},
            "no_answer": {"unexpected_documents": sum(result["unexpected_document_count"] for result in results), "cases": sum(result["case_type"] == "no_answer" for result in results)},
        },
        "results": results,
    }


def _relevance(case: EvalCase, doc_ids: list[str], titles: list[str]) -> tuple[float, int | None]:
    expected = set(case.relevant_doc_ids or case.relevant_titles)

    if not expected:
        return 0.0, None

    values = doc_ids if case.relevant_doc_ids else titles
    retrieved = [value for value in values if value in expected]

    if not retrieved:
        return 0.0, None

    rank = values.index(retrieved[0]) + 1
    recall = len(set(retrieved)) / len(expected)

    return round(recall, 4), rank


def _find_leaks(
    case: EvalCase,
    chunks: list[RetrievedChunk],
    checker: PermissionChecker,
) -> list[str]:
    allowed = checker.DOCUMENT_PERMISSIONS.get(case.role, {"public"})
    leaks = []

    for chunk in chunks:
        metadata = chunk.metadata or {}
        title = metadata.get("title") or ""
        permission = metadata.get("permission")

        if permission not in allowed:
            leaks.append(f"{title or chunk.id} permission={permission}")

        if title and title in case.forbidden_titles:
            leaks.append(f"{title} forbidden_for_role={case.role}")
        doc_id = metadata.get("doc_id")
        if doc_id and doc_id in case.forbidden_doc_ids:
            leaks.append(f"{doc_id} forbidden_for_role={case.role}")

    return leaks
