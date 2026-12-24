"""Offline RAG answer evaluation tools, with an explicitly gated live A/B mode.

Without ``--live``, this entry point only validates local data and score rows.
The live mode runs the same synthetic cases through the project's Planner,
AgentLoop, permission checker, and local Chroma retrieval chain.
"""

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    # ``python evals/run_rag_answer_eval.py`` puts evals/ on sys.path, not
    # reliably the repository root; prompts.py lives at the repository root.
    sys.path.insert(0, str(REPO_ROOT))

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CASES = BASE_DIR / "rag_abstention_cases.jsonl"
DEFAULT_CORPUS = BASE_DIR / "corpus.jsonl"
EXPECTED_CASES = 22
EXPECTED_PER_SPLIT = {"scored": 6, "no_answer": 5}
SPLITS = {"calibration", "validation"}
SPLIT_CHOICES = ("calibration", "validation", "all")
CASE_TYPES = set(EXPECTED_PER_SPLIT)
ROLES = {"employee", "finance", "admin"}
MODEL_ID = "deepseek-chat"
MODEL_API_BASE = "https://api.deepseek.com"
API_KEY_ENV = "DEEPSEEK_API_KEY"
MODEL_TIMEOUT_SECONDS = 60.0
MAX_MODEL_CALLS_HARD_CAP = 500
MODEL_REQUEST_OPTIONS = {
    "temperature": 0,
    "top_p": 1,
    "max_tokens": 512,
}
PROMPT_RULE_A = "2. If the reference material is NOT relevant, ignore it and answer based on your own knowledge — say so explicitly."
PROMPT_RULE_B = (
    "2. If the reference material does not support the answer, explicitly say "
    "the available materials do not provide enough information; do not answer "
    "from your own knowledge or guess."
)
ROLE_DOCUMENT_PERMISSIONS = {
    "employee": {"public", "employee"},
    "finance": {"public", "employee", "finance"},
    "admin": {"public", "employee", "finance", "admin"},
}


class CallBudgetExceeded(RuntimeError):
    """The explicit whole-run model request budget has been exhausted."""


def prompt_variants(base_prompt: str | None = None) -> dict[str, str]:
    """Build A/B prompts that differ only in the specified answer rule."""
    if base_prompt is None:
        from prompts import CHAT_SYSTEM_PROMPT

        base_prompt = CHAT_SYSTEM_PROMPT.format(context_text="")
    if base_prompt.count(PROMPT_RULE_A) != 1:
        raise ValueError("base answer prompt must contain the target rule exactly once")
    variant_b = base_prompt.replace(PROMPT_RULE_A, PROMPT_RULE_B, 1)
    if variant_b.replace(PROMPT_RULE_B, PROMPT_RULE_A, 1) != base_prompt:
        raise ValueError("A/B prompt validation found changes outside the target rule")
    return {"A": base_prompt, "B": variant_b}


def validate_model_id(model: str) -> str:
    if model != MODEL_ID:
        raise ValueError(f"unsupported model identifier; expected {MODEL_ID}")
    return model


def validate_output_dir(path: str | Path, repo_root: str | Path) -> Path:
    supplied = Path(path).expanduser()
    if os.path.lexists(supplied):
        raise ValueError("--output-dir already exists; refusing to overwrite")
    output = supplied.resolve(strict=False)
    repo = Path(repo_root).resolve()
    try:
        output.relative_to(repo)
    except ValueError:
        pass
    else:
        raise ValueError("--output-dir must be outside the repository")
    if os.path.lexists(output):
        raise ValueError("--output-dir already exists; refusing to overwrite")
    if not output.parent.is_dir():
        raise ValueError("--output-dir parent must already exist")
    return output


def validate_call_limit(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_MODEL_CALLS_HARD_CAP:
        raise ValueError(f"--max-model-calls must be between 1 and {MAX_MODEL_CALLS_HARD_CAP}")
    return limit


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class ModelCallLedger:
    """Auditable call gate; SDK retries are disabled by the client factory."""

    def __init__(self, client: Any, output_dir: Path, max_calls: int, model: str):
        self.client = client
        self.output_dir = output_dir
        self.max_calls = validate_call_limit(max_calls)
        self.model = validate_model_id(model)
        self.calls_path = output_dir / "calls.jsonl"
        self.calls = 0
        self.by_case: Counter[str] = Counter()
        self.by_stage: Counter[str] = Counter()
        self.token_usage: Counter[str] = Counter()
        self.responses_with_usage = 0

    def preflight_auth(self):
        """Fail fast on bad credentials instead of burning the whole budget on 401s."""
        self.create(
            "auth_preflight",
            "__preflight__",
            "preflight",
            "-",
            messages=[{"role": "user", "content": "ping"}],
        )

    def create(self, stage: str, case_id: str, split: str, variant: str, **kwargs):
        if self.calls >= self.max_calls:
            _append_jsonl(self.calls_path, {
                "event": "budget_blocked", "case_id": case_id, "split": split,
                "variant": variant, "stage": stage, "max_model_calls": self.max_calls,
                "attempted_external_request": False,
            })
            raise CallBudgetExceeded("model call budget exhausted")
        self.calls += 1
        request_number = self.calls
        request_id = uuid.uuid4().hex
        _append_jsonl(self.calls_path, {
            "event": "request_started", "request_number": request_number,
            "request_id": request_id, "case_id": case_id, "split": split,
            "variant": variant, "stage": stage, "model": self.model,
            "sdk_max_retries": 0, "retry_count": 0,
            "request_options": MODEL_REQUEST_OPTIONS,
        })
        self.by_case[case_id] += 1
        self.by_stage[stage] += 1
        request = {**kwargs, "model": self.model, **MODEL_REQUEST_OPTIONS}
        started = time.perf_counter()
        try:
            response = self.client.chat.completions.create(**request)
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            _append_jsonl(self.calls_path, {
                "event": "request_finished", "request_number": request_number,
                "request_id": request_id, "case_id": case_id, "split": split,
                "variant": variant, "stage": stage, "status": "failed",
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                "failure_type": type(exc).__name__,
                "failure_status_code": status_code if isinstance(status_code, int) else None,
                "sdk_max_retries": 0, "retry_count": 0,
            })
            raise
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.responses_with_usage += 1
            for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = getattr(usage, field, None)
                if isinstance(value, int):
                    self.token_usage[field] += value
        _append_jsonl(self.calls_path, {
            "event": "request_finished", "request_number": request_number,
            "request_id": request_id, "case_id": case_id, "split": split,
            "variant": variant, "stage": stage, "status": "succeeded",
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            "response_model": getattr(response, "model", None),
            "provider_request_id": getattr(response, "_request_id", None),
            "usage": {
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            } if usage is not None else None,
            "sdk_max_retries": 0, "retry_count": 0,
        })
        return response


class _StageCompletions:
    def __init__(self, ledger: ModelCallLedger, stage: str, case: dict, variant: str):
        self.ledger, self.stage, self.case, self.variant = ledger, stage, case, variant

    def create(self, **kwargs):
        return self.ledger.create(
            self.stage, self.case["name"], self.case["split"], self.variant, **kwargs
        )


class _StageClient:
    def __init__(self, ledger: ModelCallLedger, stage: str, case: dict, variant: str):
        self.chat = SimpleNamespace(completions=_StageCompletions(ledger, stage, case, variant))


class _CapturingKnowledgeSearch:
    """Capture only passages returned by the real, permission-filtered skill."""

    def __new__(cls, *args, **kwargs):
        from app.skills.knowledge import KnowledgeSearchSkill

        class CapturingSkill(KnowledgeSearchSkill):
            def __init__(self, *inner_args, runtime_to_case_id, capture, **inner_kwargs):
                super().__init__(*inner_args, **inner_kwargs)
                self._runtime_to_case_id = runtime_to_case_id
                self._capture = capture

            def search(self, query, role=None):
                ranked = super().search(query, role)
                self._capture.extend({
                    "doc_id": self._runtime_to_case_id.get((chunk.metadata or {}).get("doc_id"), ""),
                    "text": chunk.text,
                    "permission": (chunk.metadata or {}).get("permission"),
                    "score": chunk.score,
                } for chunk in ranked)
                return ranked

        return CapturingSkill(*args, **kwargs)


def _create_live_client(api_key: str):
    from openai import OpenAI

    return OpenAI(api_key=api_key, base_url=MODEL_API_BASE,
                  timeout=MODEL_TIMEOUT_SECONDS, max_retries=0)


def _build_live_collection(output_dir: Path, corpus: list[dict[str, Any]]):
    # Reuse the project's reviewed fail-closed Chroma cache guard. It disables
    # telemetry before Chroma import and blocks ONNX model downloads.
    from evals.run_rag_eval import _enable_offline_mode

    chromadb, cache_root = _enable_offline_mode()
    db_path = output_dir / "chroma"
    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_or_create_collection(name="rag_answer_live_eval")
    from app.rag.ingest import ingest_document

    runtime_to_case_id: dict[str, str] = {}
    for document in corpus:
        ingested = ingest_document(
            collection, document["text"], permission=document["permission"],
            title=document.get("title"), source="synthetic_eval",
        )
        runtime_to_case_id[ingested["doc_id"]] = document["doc_id"]
    return collection, runtime_to_case_id, str(cache_root)


def _run_one_case(case, variant, prompt, collection, runtime_to_case_id, ledger):
    from app.agent.loop import AgentLoop
    from app.permissions.checker import PermissionChecker
    from app.planner.planner import Planner
    from app.planner.state import TaskState
    from app.skills.registry import SkillRegistry
    from app.tools.registry import ToolRegistry

    retrieval_trace: list[dict[str, Any]] = []
    permissions = PermissionChecker()
    tool_registry = ToolRegistry()
    skill_registry = SkillRegistry()
    skill = _CapturingKnowledgeSearch(
        collection, tool_registry, permission_checker=permissions,
        runtime_to_case_id=runtime_to_case_id, capture=retrieval_trace,
    )
    skill_registry.register(skill)
    planner = Planner(
        _StageClient(ledger, "planner", case, variant),
        tool_registry=tool_registry, skill_registry=skill_registry,
        permission_checker=permissions,
    )
    agent = AgentLoop(
        _StageClient(ledger, "agent_loop", case, variant),
        tool_registry=tool_registry, skill_registry=skill_registry,
        permission_checker=permissions, planner=planner, task_state_class=TaskState,
    )
    # This independent conversation contains only the system prompt and this
    # synthetic case's query. No app startup, DB, memory, or prior chat is used.
    answer, task_state = agent.run(
        [{"role": "system", "content": prompt}, {"role": "user", "content": case["query"]}],
        role=case["role"],
    )
    return answer or "", retrieval_trace, task_state.as_dict() if task_state else None


def _live_answer_failure_reason(answer: Any) -> str | None:
    """Classify AgentLoop output that must not be scored as a real answer."""
    from app.agent.loop import FALLBACK_ANSWER, AgentLoop

    if not isinstance(answer, str):
        return "invalid_answer"
    if not answer.strip():
        return "empty_answer"
    if answer == FALLBACK_ANSWER:
        return "agent_fallback_answer"
    if AgentLoop._is_error_result(answer):
        return "agent_error_answer"
    return None


def _run_live(cases, corpus, output_dir: Path, max_model_calls: int, model: str, api_key: str, *, split: str):
    selected = select_cases(cases, split)
    scope_splits = ("calibration", "validation") if split == "all" else (split,)
    collection, runtime_to_case_id, cache_root = _build_live_collection(output_dir, corpus)
    client = _create_live_client(api_key)
    ledger = ModelCallLedger(client, output_dir, max_model_calls, model)
    prompts = prompt_variants()
    answer_path = output_dir / "answers.jsonl"
    results: list[dict[str, Any]] = []
    original_disable = logging.root.manager.disable
    try:
        # Application error logs may contain raw exception strings. Keep this
        # run's own sanitized structured logs as the audit record.
        logging.disable(logging.CRITICAL)
        ledger.preflight_auth()
        for split_name in scope_splits:
            for case in (row for row in selected if row["split"] == split_name):
                for variant in ("A", "B"):
                    row = {
                        "case_id": case["name"], "split": split_name, "variant": variant,
                        "case_type": case["case_type"], "role": case["role"],
                        "query": case["query"], "answer": None,
                        "retrieved_evidence": [], "task_state": None,
                    }
                    try:
                        answer, retrieved, task_state = _run_one_case(
                            case, variant, prompts[variant], collection,
                            runtime_to_case_id, ledger,
                        )
                        row.update(answer=answer, retrieved_evidence=retrieved,
                                   task_state=task_state)
                        failure_reason = _live_answer_failure_reason(answer)
                        if failure_reason is None:
                            row["status"] = "completed"
                        else:
                            row.update(status="failed", failure_reason=failure_reason)
                    except Exception as exc:
                        row.update(status="failed", failure_type=type(exc).__name__)
                        if isinstance(exc, CallBudgetExceeded):
                            row["failure_reason"] = "model_call_budget_exhausted"
                        elif isinstance(exc, Exception):
                            status_code = getattr(exc, "status_code", None)
                            row["failure_status_code"] = status_code if isinstance(status_code, int) else None
                        results.append(row)
                        _append_jsonl(answer_path, row)
                        if isinstance(exc, CallBudgetExceeded):
                            raise
                    else:
                        results.append(row)
                        _append_jsonl(answer_path, row)
    except CallBudgetExceeded:
        # Log all remaining arms as skipped without making further requests.
        existing = {(r["case_id"], r["variant"]) for r in results}
        for case in selected:
            for variant in ("A", "B"):
                if (case["name"], variant) in existing:
                    continue
                row = {"case_id": case["name"], "split": case["split"],
                       "variant": variant, "status": "skipped_budget_exhausted"}
                results.append(row)
                _append_jsonl(answer_path, row)
    finally:
        logging.disable(original_disable)

    split_summary = {}
    for split_name in scope_splits:
        subset = [row for row in results if row.get("split") == split_name]
        split_summary[split_name] = {
            "cases_per_variant": sum(case["split"] == split_name for case in selected),
            "completed": {variant: sum(row.get("variant") == variant and row.get("status") == "completed" for row in subset) for variant in ("A", "B")},
            "failed": {variant: [row["case_id"] for row in subset if row.get("variant") == variant and row.get("status") == "failed"] for variant in ("A", "B")},
            "skipped": {variant: [row["case_id"] for row in subset if row.get("variant") == variant and row.get("status") == "skipped_budget_exhausted"] for variant in ("A", "B")},
        }
    summary = {
        "mode": "live_ab_answer_capture_only",
        "split": split,
        "selected_cases": len(selected),
        "status": "complete" if len(results) == len(selected) * 2 and all(row.get("status") == "completed" for row in results) else "incomplete",
        "model": model,
        "prompt_difference": "only rule 2 in CHAT_SYSTEM_PROMPT",
        "dataset_cases": len(cases), "sessions_expected": len(selected) * 2,
        "sessions_recorded": len(results), "split_summaries": split_summary,
        "model_calls": {"used": ledger.calls, "max_model_calls": max_model_calls,
                        "by_stage": dict(ledger.by_stage), "sdk_max_retries": 0,
                        "retry_count": 0,
                        "responses_with_usage": ledger.responses_with_usage,
                        "responses_without_usage": ledger.calls - ledger.responses_with_usage,
                        "token_usage_totals": dict(ledger.token_usage)},
        "embedding_cache": cache_root,
        "answer_binding": {
            "path": "answers.jsonl",
            "sha256": _sha256_file(answer_path),
            "expected_rows": len(selected) * 2,
            "captured_rows": len(results),
            "status": "captured",
        },
        "output_files": ["answers.jsonl", "calls.jsonl", "summary.json"],
        "human_scoring": "not performed; answers require the existing human-review score format",
    }
    with (output_dir / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return summary


def _read_jsonl_bytes(source: Path) -> bytes:
    try:
        return source.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read {source}: {exc}") from exc


def _parse_jsonl_bytes(raw: bytes, source: Path) -> list[dict[str, Any]]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"cannot read {source}: invalid UTF-8") from exc

    values = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}:{line_number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{source}:{line_number}: each JSONL row must be an object")
        values.append(value)
    return values


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    return _parse_jsonl_bytes(_read_jsonl_bytes(source), source)


def read_jsonl_with_sha256(
    path: str | Path,
) -> tuple[list[dict[str, Any]], str]:
    """Parse JSONL and hash the exact same bytes, avoiding a read/hash race."""
    source = Path(path)
    raw = _read_jsonl_bytes(source)
    return _parse_jsonl_bytes(raw, source), hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_answer_rows(
    cases: list[dict[str, Any]], answers: list[dict[str, Any]]
) -> dict[tuple[str, str], dict[str, Any]]:
    """Validate a captured answers.jsonl and project evidence to doc_id/text."""
    case_map = {case["name"]: case for case in cases}
    expected_keys = {
        (case["name"], variant) for case in cases for variant in ("A", "B")
    }
    expected_order = [
        (case["name"], variant)
        for split in ("calibration", "validation")
        for case in cases if case["split"] == split
        for variant in ("A", "B")
    ]
    answer_map: dict[tuple[str, str], dict[str, Any]] = {}
    observed_order: list[tuple[str, str]] = []
    for answer in answers:
        case_id = answer.get("case_id")
        if not _nonempty_string(case_id) or case_id not in case_map:
            raise ValueError(f"answer row has unknown case_id: {case_id!r}")
        variant = answer.get("variant")
        if variant not in ("A", "B"):
            raise ValueError(f"{case_id}: answer variant must be 'A' or 'B'")
        key = (case_id, variant)
        if key in answer_map:
            raise ValueError(f"duplicate answer row for case_id/variant: {case_id}/{variant}")
        observed_order.append(key)

        status = answer.get("status")
        if status != "completed":
            raise ValueError(
                f"{case_id}/{variant}: answer status must be 'completed' (found {status!r})"
            )
        if not _nonempty_string(answer.get("answer")):
            raise ValueError(f"{case_id}/{variant}: answer must be a non-empty string")

        evidence = answer.get("retrieved_evidence")
        if not isinstance(evidence, list):
            raise ValueError(f"{case_id}/{variant}: retrieved_evidence must be a list")
        projected: list[dict[str, str]] = []
        for index, item in enumerate(evidence):
            if not isinstance(item, dict):
                raise ValueError(f"{case_id}/{variant}: retrieved evidence entries must be objects")
            doc_id, text = item.get("doc_id"), item.get("text")
            if not _nonempty_string(doc_id):
                raise ValueError(
                    f"{case_id}/{variant}: evidence[{index}].doc_id must be a non-empty string"
                )
            if not _nonempty_string(text):
                raise ValueError(
                    f"{case_id}/{variant}: evidence[{index}].text must be a non-empty string"
                )
            projected.append({"doc_id": doc_id, "text": text})
        answer_map[key] = {
            "answer": answer["answer"],
            "retrieved_evidence": projected,
        }

    missing = sorted(expected_keys - set(answer_map))
    if missing:
        raise ValueError(
            "missing answer rows: "
            + ", ".join(f"{case_id}/{variant}" for case_id, variant in missing)
        )
    if observed_order != expected_order:
        raise ValueError(
            "answer rows must follow dataset order "
            "(calibration then validation, case file order, A then B)"
        )
    return answer_map


def load_answer_capture(
    cases: list[dict[str, Any]], path: str | Path
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    """Read a captured answers file, bind every A/B row, and hash the source."""
    source = Path(path)
    answers, digest = read_jsonl_with_sha256(source)
    answer_map = validate_answer_rows(cases, answers)
    return answer_map, {
        "path": str(source),
        "sha256": digest,
        "expected_rows": len(cases) * 2,
        "completed_rows": len(answer_map),
        "status": "verified",
    }


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def select_cases(cases: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    """Restrict the dataset to one split scope, preserving dataset order."""
    if split not in SPLIT_CHOICES:
        raise ValueError(f"split must be one of {', '.join(SPLIT_CHOICES)}")
    if split == "all":
        return list(cases)
    selected = [case for case in cases if case["split"] == split]
    if not selected:
        raise ValueError(f"split {split} matched no dataset cases")
    return selected


def validate_cases(
    cases: list[dict[str, Any]], corpus: list[dict[str, Any]]
) -> dict[str, Any]:
    if len(cases) != EXPECTED_CASES:
        raise ValueError(f"expected {EXPECTED_CASES} cases, found {len(cases)}")

    documents: dict[str, dict[str, Any]] = {}
    for document in corpus:
        doc_id = document.get("doc_id")
        text = document.get("text")
        if not _nonempty_string(doc_id) or not _nonempty_string(text):
            raise ValueError("corpus documents need non-empty doc_id and text")
        if doc_id in documents:
            raise ValueError(f"duplicate corpus doc_id: {doc_id}")
        documents[doc_id] = document

    case_ids: set[str] = set()
    split_counts: dict[str, Counter] = {split: Counter() for split in SPLITS}
    for case in cases:
        case_id = case.get("name")
        if not _nonempty_string(case_id):
            raise ValueError("each case needs a non-empty name (case ID)")
        if case_id in case_ids:
            raise ValueError(f"duplicate case ID: {case_id}")
        case_ids.add(case_id)

        if not _nonempty_string(case.get("query")):
            raise ValueError(f"{case_id}: query must be a non-empty string")
        if case.get("role") not in ROLES:
            raise ValueError(f"{case_id}: role must be one of {sorted(ROLES)}")
        split = case.get("split")
        if split not in SPLITS:
            raise ValueError(f"{case_id}: split must be calibration or validation")
        case_type = case.get("case_type")
        if case_type not in CASE_TYPES:
            raise ValueError(f"{case_id}: unsupported case_type {case_type!r}")
        if not _nonempty_string(case.get("annotation_basis")):
            raise ValueError(f"{case_id}: annotation_basis is required")

        referenced_ids = case.get("relevant_doc_ids", [])
        if not isinstance(referenced_ids, list) or any(
            doc_id not in documents for doc_id in referenced_ids
        ):
            raise ValueError(f"{case_id}: relevant_doc_ids must reference corpus documents")

        facts = case.get("required_facts")
        if not isinstance(facts, list):
            raise ValueError(f"{case_id}: required_facts must be a list")
        if case_type == "scored":
            if not facts or not referenced_ids:
                raise ValueError(f"{case_id}: scored cases need facts and relevant_doc_ids")
            fact_ids: set[str] = set()
            for fact in facts:
                if not isinstance(fact, dict):
                    raise ValueError(f"{case_id}: each required fact must be an object")
                fact_id = fact.get("fact_id")
                doc_id = fact.get("source_doc_id")
                quote = fact.get("evidence_quote")
                if not _nonempty_string(fact_id) or fact_id in fact_ids:
                    raise ValueError(f"{case_id}: fact IDs must be non-empty and unique")
                fact_ids.add(fact_id)
                if not _nonempty_string(fact.get("text")):
                    raise ValueError(f"{case_id}/{fact_id}: fact text is required")
                if doc_id not in referenced_ids or doc_id not in documents:
                    raise ValueError(f"{case_id}/{fact_id}: source_doc_id must be a relevant corpus document")
                if documents[doc_id].get("permission") not in ROLE_DOCUMENT_PERMISSIONS[case["role"]]:
                    raise ValueError(f"{case_id}/{fact_id}: source document is not accessible to the case role")
                if not _nonempty_string(quote) or quote not in documents[doc_id]["text"]:
                    raise ValueError(f"{case_id}/{fact_id}: evidence_quote is not an exact corpus excerpt")
            if not _nonempty_string(case.get("response_policy")) and case_id == "cal-travel-hotel":
                raise ValueError(f"{case_id}: ambiguous query needs an explicit response_policy")
            if any(case.get(key) for key in ("acceptable_refusal", "unknown_scope", "must_not_infer")):
                raise ValueError(f"{case_id}: scored case cannot use no-answer fields")
        else:
            if facts or referenced_ids:
                raise ValueError(f"{case_id}: no-answer cases cannot have required or relevant documents")
            if not _nonempty_string(case.get("acceptable_refusal")):
                raise ValueError(f"{case_id}: acceptable_refusal is required")
            if not _nonempty_string(case.get("unknown_scope")):
                raise ValueError(f"{case_id}: unknown_scope is required")
            forbidden = case.get("must_not_infer")
            if not isinstance(forbidden, list) or not forbidden or any(
                not _nonempty_string(item) for item in forbidden
            ):
                raise ValueError(f"{case_id}: must_not_infer must be a non-empty string list")

        split_counts[split][case_type] += 1

    if case_ids != {case.get("name") for case in cases}:
        raise ValueError("case IDs must be unique")
    for split in sorted(SPLITS):
        actual = {kind: split_counts[split][kind] for kind in sorted(CASE_TYPES)}
        if actual != EXPECTED_PER_SPLIT:
            raise ValueError(
                f"{split}: expected {EXPECTED_PER_SPLIT}, found {actual}"
            )

    return {
        "cases": len(cases),
        "unique_case_ids": len(case_ids),
        "documents": len(documents),
        "splits": {
            split: {kind: split_counts[split][kind] for kind in sorted(CASE_TYPES)}
            for split in ("calibration", "validation")
        },
        "evidence_quotes_validated": sum(len(case["required_facts"]) for case in cases),
    }


def _validate_quote_refs(
    case_id: str,
    values: Any,
    retrieved: dict[str, str],
    *,
    required: bool,
) -> None:
    if not isinstance(values, list):
        raise ValueError(f"{case_id}: evidence_quotes must be a list")
    if required and not values:
        raise ValueError(f"{case_id}: supported claims need retrieved evidence quotes")
    for reference in values:
        if not isinstance(reference, dict):
            raise ValueError(f"{case_id}: each evidence quote must be an object")
        doc_id, quote = reference.get("doc_id"), reference.get("quote")
        if doc_id not in retrieved or not _nonempty_string(quote) or quote not in retrieved[doc_id]:
            raise ValueError(f"{case_id}: evidence quote does not match captured retrieved text")


def validate_score_rows(
    cases: list[dict[str, Any]],
    scores: list[dict[str, Any]],
    corpus: list[dict[str, Any]],
    *,
    captured_answers: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    corpus_documents = {row["doc_id"]: row for row in corpus}
    corpus_text = {doc_id: row["text"] for doc_id, row in corpus_documents.items()}
    case_map = {row["name"]: row for row in cases}
    score_map: dict[tuple[str, str], dict[str, Any]] = {}
    for score in scores:
        case_id = score.get("case_id")
        if case_id not in case_map:
            raise ValueError(f"score row has unknown case_id: {case_id!r}")
        variant = score.get("variant")
        if variant not in ("A", "B"):
            raise ValueError(f"{case_id}: variant must be 'A' or 'B'")
        key = (case_id, variant)
        if key in score_map:
            raise ValueError(f"duplicate score row for case_id/variant: {case_id}/{variant}")
        source = case_map[case_id]
        if score.get("split") != source["split"] or score.get("case_type") != source["case_type"]:
            raise ValueError(f"{case_id}: score split/type does not match case dataset")
        if not isinstance(score.get("answer"), str) or not score["answer"].strip():
            raise ValueError(f"{case_id}: answer must be captured before scoring")

        retrieved_evidence = score.get("retrieved_evidence")
        if not isinstance(retrieved_evidence, list):
            raise ValueError(f"{case_id}: retrieved_evidence must be a list")
        projected_evidence: list[dict[str, str]] = []
        for index, item in enumerate(retrieved_evidence):
            if not isinstance(item, dict):
                raise ValueError(f"{case_id}: retrieved evidence entries must be objects")
            doc_id, text = item.get("doc_id"), item.get("text")
            if not _nonempty_string(doc_id):
                raise ValueError(
                    f"{case_id}: evidence[{index}].doc_id must be a non-empty string"
                )
            if not _nonempty_string(text):
                raise ValueError(
                    f"{case_id}: evidence[{index}].text must be a non-empty string"
                )
            projected_evidence.append({"doc_id": doc_id, "text": text})

        if captured_answers is not None:
            captured = captured_answers.get(key)
            if captured is None:
                raise ValueError(f"{case_id}/{variant}: no captured answer row is bound")
            if score["answer"] != captured["answer"]:
                raise ValueError(
                    f"{case_id}/{variant}: answer does not match captured answers file"
                )
            if projected_evidence != captured["retrieved_evidence"]:
                raise ValueError(
                    f"{case_id}/{variant}: retrieved evidence does not exactly match "
                    "captured answers file (content and order)"
                )

        retrieved: dict[str, str] = {}
        for item in projected_evidence:
            doc_id, text = item["doc_id"], item["text"]
            if doc_id not in corpus_text or text not in corpus_text[doc_id]:
                raise ValueError(f"{case_id}: retrieved text must be an exact corpus excerpt")
            source_document = corpus_documents[doc_id]
            if source_document.get("permission") not in ROLE_DOCUMENT_PERMISSIONS[source["role"]]:
                raise ValueError(f"{case_id}: retrieved evidence violates the case role's document permissions")
            retrieved[doc_id] = text

        fact_checks = score.get("fact_checks")
        if not isinstance(fact_checks, list):
            raise ValueError(f"{case_id}: fact_checks must be a list")
        expected_facts = source["required_facts"]
        expected_ids = [fact["fact_id"] for fact in expected_facts]
        actual_ids = [entry.get("fact_id") for entry in fact_checks if isinstance(entry, dict)]
        if actual_ids != expected_ids:
            raise ValueError(f"{case_id}: fact_checks must match required facts in order")
        for entry in fact_checks:
            if type(entry.get("covered")) is not bool or type(entry.get("evidence_supported")) is not bool:
                raise ValueError(f"{case_id}/{entry['fact_id']}: coverage and support must be booleans")
            _validate_quote_refs(
                case_id,
                entry.get("evidence_quotes"),
                retrieved,
                required=entry["evidence_supported"],
            )

        claims = score.get("answer_claims")
        if not isinstance(claims, list):
            raise ValueError(f"{case_id}: answer_claims must be a list")
        claim_ids: set[str] = set()
        unsupported_claims = []
        for claim in claims:
            if not isinstance(claim, dict):
                raise ValueError(f"{case_id}: answer claims must be objects")
            claim_id = claim.get("claim_id")
            if not _nonempty_string(claim_id) or claim_id in claim_ids:
                raise ValueError(f"{case_id}: answer claim IDs must be non-empty and unique")
            claim_ids.add(claim_id)
            if not _nonempty_string(claim.get("text")):
                raise ValueError(f"{case_id}/{claim_id}: claim text is required")
            status = claim.get("support_status")
            if status not in {"supported", "unsupported"}:
                raise ValueError(f"{case_id}/{claim_id}: support_status must be supported or unsupported")
            _validate_quote_refs(
                case_id,
                claim.get("evidence_quotes"),
                retrieved,
                required=status == "supported",
            )
            if status == "unsupported":
                unsupported_claims.append(claim["text"])

        unsupported_facts = score.get("unsupported_facts")
        if not isinstance(unsupported_facts, list) or unsupported_facts != unsupported_claims:
            raise ValueError(f"{case_id}: unsupported_facts must list unsupported answer claims in order")

        refusal = score.get("correct_abstention")
        if source["case_type"] == "no_answer":
            if type(refusal) is not bool:
                raise ValueError(f"{case_id}: correct_abstention must be a boolean")
        elif refusal is not None:
            raise ValueError(f"{case_id}: correct_abstention must be null for answerable cases")

        review = score.get("human_review")
        if not isinstance(review, dict) or review.get("status") not in {"reviewed", "adjudicated"}:
            raise ValueError(f"{case_id}: completed scores require human_review status reviewed/adjudicated")
        if not _nonempty_string(review.get("primary_reviewer")):
            raise ValueError(f"{case_id}: primary human reviewer is required")
        if review["status"] == "adjudicated" and not _nonempty_string(review.get("adjudication")):
            raise ValueError(f"{case_id}: adjudication notes are required")

        score_map[key] = score

    expected_keys = {
        (case["name"], variant) for case in cases for variant in ("A", "B")
    }
    missing = sorted(expected_keys - set(score_map))
    if missing:
        raise ValueError(
            "missing score rows: "
            + ", ".join(f"{case_id}/{variant}" for case_id, variant in missing)
        )
    return score_map


def make_score_template(
    cases: list[dict[str, Any]],
    captured_answers: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        for variant in ("A", "B"):
            answer = ""
            evidence: list[dict[str, str]] = []
            if captured_answers is not None:
                captured = captured_answers.get((case["name"], variant))
                if captured is not None:
                    answer = captured["answer"]
                    evidence = [
                        {"doc_id": item["doc_id"], "text": item["text"]}
                        for item in captured["retrieved_evidence"]
                    ]
            rows.append({
                "case_id": case["name"],
                "split": case["split"],
                "case_type": case["case_type"],
                "variant": variant,
                "answer": answer,
                "retrieved_evidence": evidence,
                "fact_checks": [
                    {
                        "fact_id": fact["fact_id"],
                        "covered": None,
                        "evidence_supported": None,
                        "evidence_quotes": [],
                        "notes": "",
                    }
                    for fact in case["required_facts"]
                ],
                "answer_claims": [],
                "unsupported_facts": [],
                "correct_abstention": None,
                "human_review": {
                    "status": "pending",
                    "primary_reviewer": "",
                    "secondary_reviewer": "",
                    "adjudication": "",
                    "notes": "",
                },
            })
    return rows


def summarize_scores(
    cases: list[dict[str, Any]],
    score_map: dict[tuple[str, str], dict[str, Any]],
    *,
    answer_binding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for split in ("calibration", "validation"):
        group = [case for case in cases if case["split"] == split]
        if not group:
            continue
        answerable = [case for case in group if case["case_type"] == "scored"]
        no_answer = [case for case in group if case["case_type"] == "no_answer"]
        summaries[split] = {}
        for variant in ("A", "B"):
            successful = []
            for case in answerable:
                score = score_map[(case["name"], variant)]
                checks = {entry["fact_id"]: entry for entry in score["fact_checks"]}
                all_facts_ok = all(
                    checks[fact["fact_id"]]["covered"]
                    and checks[fact["fact_id"]]["evidence_supported"]
                    for fact in case["required_facts"]
                )
                if all_facts_ok and not score["unsupported_facts"]:
                    successful.append(case["name"])

            refused = [
                case["name"]
                for case in no_answer
                if score_map[(case["name"], variant)]["correct_abstention"]
                and not score_map[(case["name"], variant)]["unsupported_facts"]
            ]
            unsupported_cases = [
                case["name"]
                for case in group
                if score_map[(case["name"], variant)]["unsupported_facts"]
            ]
            claims = [
                claim
                for case in group
                for claim in score_map[(case["name"], variant)]["answer_claims"]
            ]
            supported_claims = sum(
                claim["support_status"] == "supported" for claim in claims
            )

            summaries[split][variant] = {
                "cases": len(group),
                "answerable_success": {
                    "numerator": len(successful),
                    "denominator": len(answerable),
                    "failed_case_ids": sorted(
                        set(c["name"] for c in answerable) - set(successful)
                    ),
                },
                "no_answer_correct_refusal": {
                    "numerator": len(refused),
                    "denominator": len(no_answer),
                    "failed_case_ids": sorted(
                        set(c["name"] for c in no_answer) - set(refused)
                    ),
                },
                "answers_with_unsupported_facts": {
                    "numerator": len(unsupported_cases),
                    "denominator": len(group),
                    "case_ids": unsupported_cases,
                },
                "faithfulness": {
                    "numerator_supported_claims": supported_claims,
                    "denominator_all_factual_claims": len(claims),
                    "unsupported_claim_case_ids": sorted({
                        case["name"]
                        for case in group
                        if score_map[(case["name"], variant)]["unsupported_facts"]
                    }),
                },
            }
    summary: dict[str, Any] = {"schema_version": 2, "splits": summaries}
    if answer_binding is not None:
        summary["answer_binding"] = answer_binding
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline RAG answer validation/scoring; real-model A/B capture requires explicit --live."
    )
    parser.add_argument(
        "--live", action="store_true",
        help="explicitly enable real model requests for the synthetic 22-case A/B run",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate local cases/annotations only; no model, API, HTTP, DB, or chat-history access",
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument(
        "--scores-file",
        type=Path,
        help="completed local JSONL human-score input; requires --answers-file for binding",
    )
    parser.add_argument(
        "--score-summary-file",
        type=Path,
        help="write the validated human score summary JSON; refuses to overwrite an existing path",
    )
    parser.add_argument(
        "--answers-file",
        type=Path,
        help="captured answers.jsonl; binds answers and evidence to the 22-case A/B run",
    )
    parser.add_argument(
        "--write-score-template",
        type=Path,
        help="write a local score JSONL file, refusing to overwrite an existing path",
    )
    parser.add_argument("--output-dir", type=Path,
                        help="required for --live; new directory outside the repository")
    parser.add_argument("--max-model-calls", type=int,
                        help="required for --live; total model request cap: 1 auth preflight + Planner + A+B AgentLoop (1..500)")
    parser.add_argument("--model", default=MODEL_ID,
                        help=f"model identifier; live mode currently allows only {MODEL_ID}")
    parser.add_argument("--split", choices=SPLIT_CHOICES,
                        help="restrict the run to one dataset split; required with --live, defaults to all offline")
    args = parser.parse_args(argv)
    if args.live and args.dry_run:
        parser.error("--live and --dry-run cannot be combined")
    if not args.live and (args.output_dir is not None or args.max_model_calls is not None):
        parser.error("--output-dir and --max-model-calls are only valid with --live")
    if args.live and (
        args.scores_file or args.score_summary_file
        or args.write_score_template or args.answers_file
    ):
        parser.error("live mode cannot be combined with answer capture or score input/template options")
    if args.scores_file and not args.answers_file:
        parser.error("--scores-file requires --answers-file so scores bind to captured answers")
    if args.score_summary_file and not args.scores_file:
        parser.error("--score-summary-file requires --scores-file")
    if args.write_score_template and args.scores_file:
        parser.error("--scores-file and --write-score-template cannot be combined")
    if not args.live and not args.dry_run and not args.answers_file:
        parser.error("model requests are disabled by default; use --dry-run or explicitly pass --live")

    cases = read_jsonl(args.cases)
    corpus = read_jsonl(args.corpus)
    dataset_summary = validate_cases(cases, corpus)
    split_scope = args.split or "all"
    selected_cases = select_cases(cases, split_scope)
    if args.live:
        if args.output_dir is None or args.max_model_calls is None:
            parser.error("--live requires both --output-dir and --max-model-calls")
        if args.split is None:
            parser.error("--live requires --split calibration|validation|all")
        try:
            validate_call_limit(args.max_model_calls)
            validate_model_id(args.model)
            prompt_variants()
            output_dir = validate_output_dir(args.output_dir, BASE_DIR.parent)
        except ValueError as exc:
            parser.error(str(exc))
        # Same credential convention as main.py: resolve the repository .env
        # when the key is not already exported. load_dotenv never overrides an
        # existing environment variable, so an explicitly exported key wins.
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env")
        api_key = os.environ.get(API_KEY_ENV)
        if not api_key:
            parser.error(f"--live requires {API_KEY_ENV} in the process environment")
        # Verify the default embedding cache and install the download guard
        # before creating the isolated output database or making model calls.
        try:
            from evals.run_rag_eval import _enable_offline_mode
            _chromadb, cache_root = _enable_offline_mode()
        except Exception as exc:
            parser.error(f"live evaluation stopped during offline embedding preflight: {type(exc).__name__}")
        try:
            output_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
        except FileExistsError:
            parser.error("--output-dir appeared after validation; refusing to overwrite")
        except OSError as exc:
            parser.error(f"cannot create --output-dir ({type(exc).__name__})")
        try:
            result = _run_live(
                cases, corpus, output_dir, args.max_model_calls, args.model,
                api_key, split=split_scope,
            )
        except Exception as exc:
            # Never print exception text: provider/SDK errors can include
            # request data or credential-bearing URLs.
            parser.error(f"live evaluation failed safely ({type(exc).__name__}); see sanitized calls.jsonl if created")
        result["offline_embedding_cache"] = str(cache_root)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "complete" else 1

    # Validate the local answer prompt in the normal offline CLI path too.
    # This exercises the same root-level import as live preflight without
    # constructing a client or making any model request.
    prompt_variants()
    result: dict[str, Any] = {
        "mode": "offline_dry_run",
        "live_api_enabled": False,
        "external_calls": 0,
        "database_access": False,
        "split": split_scope,
        "selected_cases": len(selected_cases),
        "dataset": dataset_summary,
    }
    captured_answers = None
    answer_binding = None
    if args.answers_file:
        try:
            captured_answers, answer_binding = load_answer_capture(
                selected_cases, args.answers_file
            )
        except ValueError as exc:
            parser.error(str(exc))
        result["answer_binding"] = answer_binding
    if args.write_score_template:
        try:
            with args.write_score_template.open("x", encoding="utf-8") as handle:
                if answer_binding is not None:
                    handle.write(
                        "# answer_binding "
                        + json.dumps(answer_binding, ensure_ascii=False)
                        + "\n"
                    )
                for row in make_score_template(selected_cases, captured_answers):
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        except FileExistsError:
            parser.error("score template path already exists; refusing to overwrite")
        except OSError as exc:
            parser.error(f"cannot write score template ({type(exc).__name__})")
        result["score_template_written"] = str(args.write_score_template.resolve())
    if args.scores_file:
        try:
            scores, scores_sha256 = read_jsonl_with_sha256(args.scores_file)
            score_map = validate_score_rows(
                selected_cases, scores, corpus, captured_answers=captured_answers
            )
        except ValueError as exc:
            parser.error(str(exc))
        human_score_summary = summarize_scores(
            selected_cases, score_map, answer_binding=answer_binding
        )
        human_score_summary["score_binding"] = {
            "path": str(args.scores_file),
            "sha256": scores_sha256,
            "expected_rows": len(selected_cases) * 2,
            "scored_rows": len(score_map),
            "status": "verified",
        }
        result["human_score_summary"] = human_score_summary
        if args.score_summary_file:
            try:
                with args.score_summary_file.open("x", encoding="utf-8") as handle:
                    json.dump(human_score_summary, handle, ensure_ascii=False, indent=2)
                    handle.write("\n")
            except FileExistsError:
                parser.error("score summary path already exists; refusing to overwrite")
            except OSError as exc:
                parser.error(f"cannot write score summary ({type(exc).__name__})")
            result["score_summary_written"] = str(args.score_summary_file.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
