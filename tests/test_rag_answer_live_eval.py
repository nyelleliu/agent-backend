import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from evals import run_rag_answer_eval as answer_eval


class FakeCompletions:
    def __init__(self, response=None, error=None):
        self.response = response or SimpleNamespace(
            model=answer_eval.MODEL_ID,
            _request_id="req-test",
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=4, total_tokens=7),
        )
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


def _ledger(tmp_path, fake, max_calls=2):
    tmp_path.mkdir(exist_ok=True)
    client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    return answer_eval.ModelCallLedger(client, tmp_path, max_calls, answer_eval.MODEL_ID)


def test_default_path_never_creates_client_or_runs_live(monkeypatch, capsys):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("default path must not create a client or call the model")

    monkeypatch.setattr(answer_eval, "_create_live_client", forbidden)
    monkeypatch.setattr(answer_eval, "_run_live", forbidden)
    with pytest.raises(SystemExit) as exc:
        answer_eval.main([])
    assert exc.value.code == 2
    assert "disabled by default" in capsys.readouterr().err


def test_script_cli_from_repo_root_imports_prompt_offline():
    completed = subprocess.run(
        [sys.executable, "evals/run_rag_answer_eval.py", "--dry-run"],
        cwd=answer_eval.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["dataset"]["cases"] == 22
    assert report["live_api_enabled"] is False


def test_ab_prompts_differ_only_in_target_answer_rule():
    prompts = answer_eval.prompt_variants()
    assert prompts["A"].count(answer_eval.PROMPT_RULE_A) == 1
    assert prompts["B"].replace(answer_eval.PROMPT_RULE_B, answer_eval.PROMPT_RULE_A, 1) == prompts["A"]


def test_model_call_limit_blocks_before_extra_request_and_logs_usage(tmp_path):
    fake = FakeCompletions()
    ledger = _ledger(tmp_path / "out", fake, max_calls=1)
    ledger.create("planner", "case-1", "calibration", "A", messages=[])
    with pytest.raises(answer_eval.CallBudgetExceeded):
        ledger.create("agent_loop", "case-1", "calibration", "A", messages=[])
    assert len(fake.calls) == 1
    assert fake.calls[0]["model"] == answer_eval.MODEL_ID
    assert fake.calls[0]["temperature"] == 0
    assert fake.calls[0]["top_p"] == 1
    assert fake.calls[0]["max_tokens"] == 512
    events = [json.loads(line) for line in (tmp_path / "out" / "calls.jsonl").read_text().splitlines()]
    assert [event["event"] for event in events] == [
        "request_started", "request_finished", "budget_blocked"
    ]
    assert events[1]["usage"] == {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}
    assert events[0]["sdk_max_retries"] == events[0]["retry_count"] == 0
    assert events[-1]["attempted_external_request"] is False


def test_call_failure_log_redacts_exception_text(tmp_path):
    secret = "api-key-super-secret"
    fake = FakeCompletions(error=RuntimeError(f"request URL contains {secret}"))
    ledger = _ledger(tmp_path / "out", fake)
    with pytest.raises(RuntimeError):
        ledger.create("agent_loop", "case-2", "validation", "B", messages=[])
    log_text = (tmp_path / "out" / "calls.jsonl").read_text(encoding="utf-8")
    assert secret not in log_text
    failed = json.loads(log_text.splitlines()[-1])
    assert failed["failure_type"] == "RuntimeError"
    assert "failure_status_code" in failed


def test_output_directory_must_be_new_and_outside_repo(tmp_path):
    repo_root = answer_eval.BASE_DIR.parent
    with pytest.raises(ValueError, match="outside the repository"):
        answer_eval.validate_output_dir(repo_root / "should-not-exist", repo_root)

    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(ValueError, match="already exists"):
        answer_eval.validate_output_dir(existing, repo_root)

    fresh = tmp_path / "fresh"
    assert answer_eval.validate_output_dir(fresh, repo_root) == fresh.resolve()


def test_live_client_disables_sdk_retries(monkeypatch):
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    key = "test-secret-value"
    answer_eval._create_live_client(key)
    assert captured == {
        "api_key": key,
        "base_url": answer_eval.MODEL_API_BASE,
        "timeout": answer_eval.MODEL_TIMEOUT_SECONDS,
        "max_retries": 0,
    }


def test_live_missing_limits_is_rejected_before_environment_key_read(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(answer_eval.os, "environ", {})
    with pytest.raises(SystemExit) as exc:
        answer_eval.main(["--live", "--output-dir", str(tmp_path / "new")])
    assert exc.value.code == 2
    assert "requires both --output-dir and --max-model-calls" in capsys.readouterr().err


def test_live_path_resolves_repo_dotenv_and_prefers_exported_key(tmp_path, monkeypatch, capsys):
    import dotenv

    loaded = []

    def fake_load_dotenv(path=None):
        loaded.append(path)
        # Real load_dotenv never overrides an already-exported variable.
        if answer_eval.API_KEY_ENV not in answer_eval.os.environ:
            monkeypatch.setenv(answer_eval.API_KEY_ENV, "dotenv-provided-key")
        return True

    monkeypatch.setattr(dotenv, "load_dotenv", fake_load_dotenv)
    monkeypatch.delenv(answer_eval.API_KEY_ENV, raising=False)
    monkeypatch.setattr(
        "evals.run_rag_eval._enable_offline_mode",
        lambda: (object(), "cache-root"),
    )
    seen = {}

    def fake_run_live(cases, corpus, output_dir, max_model_calls, model, api_key, *, split):
        seen["api_key"] = api_key
        seen["split"] = split
        return {"status": "complete"}

    monkeypatch.setattr(answer_eval, "_run_live", fake_run_live)

    output_dir = tmp_path / "live-out"
    assert answer_eval.main([
        "--live", "--output-dir", str(output_dir), "--max-model-calls", "4",
        "--split", "all",
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert loaded == [answer_eval.REPO_ROOT / ".env"]
    assert seen["api_key"] == "dotenv-provided-key"
    assert seen["split"] == "all"
    assert output["status"] == "complete"

    # An explicitly exported key must win over the .env value.
    loaded.clear()
    monkeypatch.setenv(answer_eval.API_KEY_ENV, "exported-key")
    output_dir2 = tmp_path / "live-out-2"
    assert answer_eval.main([
        "--live", "--output-dir", str(output_dir2), "--max-model-calls", "4",
        "--split", "all",
    ]) == 0
    capsys.readouterr()
    assert loaded == [answer_eval.REPO_ROOT / ".env"]
    assert seen["api_key"] == "exported-key"
    assert seen["split"] == "all"


def test_answer_failure_reason_classifies_agent_output():
    assert answer_eval._live_answer_failure_reason(None) == "invalid_answer"
    assert answer_eval._live_answer_failure_reason(123) == "invalid_answer"
    assert answer_eval._live_answer_failure_reason("   ") == "empty_answer"
    assert answer_eval._live_answer_failure_reason("") == "empty_answer"
    assert answer_eval._live_answer_failure_reason(
        "Sorry, I couldn't complete this after several tool calls."
    ) == "agent_fallback_answer"
    assert answer_eval._live_answer_failure_reason(
        "Error: agent context budget exceeded"
    ) == "agent_error_answer"
    assert answer_eval._live_answer_failure_reason(
        "Permission denied: role 'employee' cannot use skill 'x'"
    ) == "agent_error_answer"
    assert answer_eval._live_answer_failure_reason("酒店政策规定住宿费上限为800元。") is None
    assert answer_eval._live_answer_failure_reason("现有资料未提供所问信息。") is None


def _offline_run_live(tmp_path, monkeypatch, fake_run_one_case, *, split="all", max_calls=500):
    cases = answer_eval.read_jsonl(answer_eval.DEFAULT_CASES)
    corpus = answer_eval.read_jsonl(answer_eval.DEFAULT_CORPUS)
    output_dir = tmp_path / "live-out"
    output_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        answer_eval, "_build_live_collection",
        lambda out, docs: (object(), {}, "cache-root"),
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    monkeypatch.setattr(answer_eval, "_create_live_client", lambda api_key: client)
    monkeypatch.setattr(answer_eval, "_run_one_case", fake_run_one_case)
    summary = answer_eval._run_live(
        cases, corpus, output_dir, max_calls, answer_eval.MODEL_ID, "test-key",
        split=split,
    )
    return summary, output_dir


def test_live_run_marks_fallback_and_error_answers_as_failed(tmp_path, monkeypatch):
    fallback = "Sorry, I couldn't complete this after several tool calls."

    def fake_run_one_case(case, variant, prompt, collection, mapping, ledger):
        if case["name"] == "cal-travel-hotel" and variant == "A":
            return fallback, [], None
        if case["name"] == "val-no-founder" and variant == "B":
            return "Error: planner context budget exceeded; request and allowed capabilities do not fit.", [], None
        if case["name"] == "cal-no-weather" and variant == "B":
            return "   ", [], None
        return "根据资料作答。", [{"doc_id": "travel_policy", "text": "文本"}], None

    summary, output_dir = _offline_run_live(tmp_path, monkeypatch, fake_run_one_case)

    assert summary["status"] == "incomplete"
    assert summary["split_summaries"]["calibration"]["failed"]["A"] == ["cal-travel-hotel"]
    assert summary["split_summaries"]["calibration"]["failed"]["B"] == ["cal-no-weather"]
    assert summary["split_summaries"]["validation"]["failed"]["B"] == ["val-no-founder"]
    assert summary["split_summaries"]["calibration"]["completed"]["A"] == 10
    assert summary["split_summaries"]["calibration"]["completed"]["B"] == 10
    assert summary["split_summaries"]["validation"]["completed"]["A"] == 11
    assert summary["split_summaries"]["validation"]["completed"]["B"] == 10
    assert summary["model_calls"]["used"] == 1
    assert summary["model_calls"]["by_stage"] == {"auth_preflight": 1}

    answers_path = output_dir / "answers.jsonl"
    rows = {
        (row["case_id"], row["variant"]): row
        for row in [json.loads(line) for line in answers_path.read_text(encoding="utf-8").splitlines()]
    }
    assert rows[("cal-travel-hotel", "A")]["status"] == "failed"
    assert rows[("cal-travel-hotel", "A")]["failure_reason"] == "agent_fallback_answer"
    assert rows[("val-no-founder", "B")]["failure_reason"] == "agent_error_answer"
    assert rows[("cal-no-weather", "B")]["failure_reason"] == "empty_answer"
    assert rows[("cal-travel-hotel", "B")]["status"] == "completed"
    assert len(rows) == 44

    assert summary["answer_binding"] == {
        "path": "answers.jsonl",
        "sha256": hashlib.sha256(answers_path.read_bytes()).hexdigest(),
        "expected_rows": 44,
        "captured_rows": 44,
        "status": "captured",
    }


def test_live_run_is_complete_when_every_answer_is_real(tmp_path, monkeypatch):
    def fake_run_one_case(case, variant, prompt, collection, mapping, ledger):
        return "现有资料未提供所问信息。", [], None

    summary, output_dir = _offline_run_live(tmp_path, monkeypatch, fake_run_one_case)

    assert summary["status"] == "complete"
    assert summary["sessions_recorded"] == 44
    answers_path = output_dir / "answers.jsonl"
    assert summary["answer_binding"]["sha256"] == hashlib.sha256(
        answers_path.read_bytes()
    ).hexdigest()


def test_live_run_fails_fast_when_auth_is_rejected(tmp_path, monkeypatch):
    class FakeAuthError(Exception):
        status_code = 401

    def reject(**_kwargs):
        raise FakeAuthError("Authentication Fails, Your api key: ****5732 is invalid")

    bad_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=reject))
    )

    def no_arm_may_run(*_args, **_kwargs):
        raise AssertionError("no case may run after the auth preflight fails")

    cases = answer_eval.read_jsonl(answer_eval.DEFAULT_CASES)
    corpus = answer_eval.read_jsonl(answer_eval.DEFAULT_CORPUS)
    output_dir = tmp_path / "live-auth-fail"
    output_dir.mkdir()
    monkeypatch.setattr(
        answer_eval, "_build_live_collection",
        lambda out, docs: (object(), {}, "cache-root"),
    )
    monkeypatch.setattr(answer_eval, "_create_live_client", lambda api_key: bad_client)
    monkeypatch.setattr(answer_eval, "_run_one_case", no_arm_may_run)

    with pytest.raises(FakeAuthError):
        answer_eval._run_live(
            cases, corpus, output_dir, 500, answer_eval.MODEL_ID, "bad-key",
            split="all",
        )

    events = [
        json.loads(line)
        for line in (output_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [event["event"] for event in events] == [
        "request_started", "request_finished"
    ]
    assert events[0]["stage"] == "auth_preflight"
    assert events[1]["status"] == "failed"
    assert events[1]["failure_type"] == "FakeAuthError"
    assert events[1]["failure_status_code"] == 401
    assert "****5732" not in (output_dir / "calls.jsonl").read_text(encoding="utf-8")
    assert not (output_dir / "answers.jsonl").exists()
    assert not (output_dir / "summary.json").exists()


def test_live_requires_split_before_environment_key_read(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(answer_eval.os, "environ", {})
    with pytest.raises(SystemExit) as exc:
        answer_eval.main([
            "--live",
            "--output-dir", str(tmp_path / "new"),
            "--max-model-calls", "4",
        ])
    assert exc.value.code == 2
    assert "--live requires --split" in capsys.readouterr().err


@pytest.mark.parametrize("split", ["calibration", "validation"])
def test_live_split_runs_only_the_selected_split(tmp_path, monkeypatch, split):
    def fake_run_one_case(case, variant, prompt, collection, mapping, ledger):
        assert case["split"] == split
        return "现有资料未提供所问信息。", [], None

    summary, output_dir = _offline_run_live(
        tmp_path, monkeypatch, fake_run_one_case, split=split
    )

    assert summary["split"] == split
    assert summary["selected_cases"] == 11
    assert summary["dataset_cases"] == 22
    assert summary["sessions_expected"] == 22
    assert summary["sessions_recorded"] == 22
    assert summary["status"] == "complete"
    assert set(summary["split_summaries"]) == {split}
    assert summary["split_summaries"][split]["cases_per_variant"] == 11
    assert summary["answer_binding"]["expected_rows"] == 22
    assert summary["answer_binding"]["captured_rows"] == 22

    rows = [
        json.loads(line)
        for line in (output_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 22
    assert {row["split"] for row in rows} == {split}
    assert len({(row["case_id"], row["variant"]) for row in rows}) == 22
    assert all(row["case_id"].startswith(split[:3] + "-") for row in rows)


def test_live_split_budget_exhaustion_is_limited_to_the_selected_split(tmp_path, monkeypatch):
    def fake_run_one_case(case, variant, prompt, collection, mapping, ledger):
        ledger.create("planner", case["name"], case["split"], variant, messages=[])
        ledger.create("agent_loop", case["name"], case["split"], variant, messages=[])
        return "现有资料未提供所问信息。", [], None

    summary, output_dir = _offline_run_live(
        tmp_path, monkeypatch, fake_run_one_case,
        split="calibration", max_calls=2,
    )

    assert summary["split"] == "calibration"
    assert summary["selected_cases"] == 11
    assert summary["sessions_recorded"] == 22
    assert summary["status"] == "incomplete"
    assert summary["model_calls"]["used"] == 2
    assert set(summary["split_summaries"]) == {"calibration"}
    calibration = summary["split_summaries"]["calibration"]
    assert len(calibration["skipped"]["A"]) == 10
    assert len(calibration["skipped"]["B"]) == 11

    rows = [
        json.loads(line)
        for line in (output_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 22
    assert {row["split"] for row in rows} == {"calibration"}
    assert all(row["case_id"].startswith("cal-") for row in rows)
    assert sum(row["status"] == "skipped_budget_exhausted" for row in rows) == 21
    assert sum(row["status"] == "failed" for row in rows) == 1


def test_live_split_runs_write_into_separate_output_directories(tmp_path, monkeypatch):
    def fake_run_one_case(case, variant, prompt, collection, mapping, ledger):
        return "现有资料未提供所问信息。", [], None

    cal_summary, cal_dir = _offline_run_live(
        tmp_path / "cal", monkeypatch, fake_run_one_case, split="calibration"
    )
    val_summary, val_dir = _offline_run_live(
        tmp_path / "val", monkeypatch, fake_run_one_case, split="validation"
    )

    assert cal_dir != val_dir
    for summary, directory, split in (
        (cal_summary, cal_dir, "calibration"),
        (val_summary, val_dir, "validation"),
    ):
        assert summary["split"] == split
        assert summary["status"] == "complete"
        persisted = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        assert persisted["split"] == split
        assert persisted["selected_cases"] == 11
        assert set(persisted["split_summaries"]) == {split}
        rows = [
            json.loads(line)
            for line in (directory / "answers.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert len(rows) == 22
        assert {row["split"] for row in rows} == {split}

