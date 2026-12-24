import builtins
import copy
import hashlib
import json

import pytest

from evals import run_rag_answer_eval as answer_eval


CASES = answer_eval.read_jsonl(answer_eval.DEFAULT_CASES)
CORPUS = answer_eval.read_jsonl(answer_eval.DEFAULT_CORPUS)
CORPUS_BY_ID = {row["doc_id"]: row for row in CORPUS}


def _human_score_rows(
    *,
    fail_calibration=False,
    fail_validation=False,
    variant_failures=None,
    split="all",
):
    variant_failures = set(variant_failures or ())
    rows = []
    for case in answer_eval.select_cases(CASES, split):
        answerable = case["case_type"] == "scored"
        retrieved = {
            doc_id: CORPUS_BY_ID[doc_id]["text"]
            for doc_id in case.get("relevant_doc_ids", [])
        }
        for variant in ("A", "B"):
            forced_failure = (case["name"], variant) in variant_failures
            fail_scored = forced_failure or (
                fail_calibration and case["name"] == "cal-travel-city-limit"
            )
            fail_refusal = forced_failure or (
                fail_validation and case["name"] == "val-no-founder"
            )
            fact_checks = []
            claims = []
            if answerable:
                for fact in case["required_facts"]:
                    quote_ref = {
                        "doc_id": fact["source_doc_id"],
                        "quote": fact["evidence_quote"],
                    }
                    fact_checks.append({
                        "fact_id": fact["fact_id"],
                        "covered": not fail_scored,
                        "evidence_supported": True,
                        "evidence_quotes": [quote_ref],
                        "notes": "",
                    })
                    claims.append({
                        "claim_id": fact["fact_id"],
                        "text": fact["text"],
                        "support_status": "supported",
                        "evidence_quotes": [quote_ref],
                    })

            unsupported = []
            correct_abstention = None
            if not answerable:
                correct_abstention = not fail_refusal
                if fail_refusal:
                    claims.append({
                        "claim_id": "unsupported-founder",
                        "text": "公司创始人为张某",
                        "support_status": "unsupported",
                        "evidence_quotes": [],
                    })
                    unsupported.append("公司创始人为张某")

            rows.append({
                "case_id": case["name"],
                "split": case["split"],
                "case_type": case["case_type"],
                "variant": variant,
                "answer": "根据资料作答。" if answerable else "现有资料未提供所问信息。",
                "retrieved_evidence": [
                    {"doc_id": doc_id, "text": text}
                    for doc_id, text in retrieved.items()
                ],
                "fact_checks": fact_checks,
                "answer_claims": claims,
                "unsupported_facts": unsupported,
                "correct_abstention": correct_abstention,
                "human_review": {
                    "status": "reviewed",
                    "primary_reviewer": "reviewer-a",
                    "secondary_reviewer": "",
                    "adjudication": "",
                    "notes": "fixture",
                },
            })
    return rows


def _answer_rows(split="all"):
    rows = []
    for score in _human_score_rows(split=split):
        rows.append({
            "case_id": score["case_id"],
            "split": score["split"],
            "case_type": score["case_type"],
            "variant": score["variant"],
            "status": "completed",
            "answer": score["answer"],
            "retrieved_evidence": [
                {
                    "doc_id": item["doc_id"],
                    "text": item["text"],
                    "permission": "synthetic",
                    "score": 0.5,
                }
                for item in score["retrieved_evidence"]
            ],
        })
    return rows


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _load_capture(tmp_path, rows=None, split="all"):
    rows = _answer_rows(split=split) if rows is None else rows
    path = _write_jsonl(tmp_path / "answers.jsonl", rows)
    return path, answer_eval.load_answer_capture(
        answer_eval.select_cases(CASES, split), path
    )


def test_case_annotations_have_valid_exact_evidence_and_splits():
    report = answer_eval.validate_cases(CASES, CORPUS)
    assert report["cases"] == 22
    assert report["unique_case_ids"] == 22
    assert report["splits"] == {
        "calibration": {"no_answer": 5, "scored": 6},
        "validation": {"no_answer": 5, "scored": 6},
    }
    assert report["evidence_quotes_validated"] > 0


def test_case_annotation_rejects_quote_not_in_source():
    cases = copy.deepcopy(CASES)
    cases[0]["required_facts"][0]["evidence_quote"] = "住宿费为999元"
    with pytest.raises(ValueError, match="not an exact corpus excerpt"):
        answer_eval.validate_cases(cases, CORPUS)


def test_case_validation_rejects_bad_split_counts_and_duplicate_ids():
    cases = copy.deepcopy(CASES)
    cases[0]["split"] = "validation"
    with pytest.raises(ValueError, match="calibration: expected"):
        answer_eval.validate_cases(cases, CORPUS)

    cases = copy.deepcopy(CASES)
    cases[1]["name"] = cases[0]["name"]
    with pytest.raises(ValueError, match="duplicate case ID"):
        answer_eval.validate_cases(cases, CORPUS)


def test_score_validation_rejects_evidence_not_in_retrieved_context():
    scores = _human_score_rows()
    scores[0]["fact_checks"][0]["evidence_quotes"][0]["quote"] = "not in retrieval"
    with pytest.raises(ValueError, match="does not match captured retrieved text"):
        answer_eval.validate_score_rows(CASES, scores, CORPUS)


def test_score_validation_rejects_retrieved_document_outside_case_role():
    scores = _human_score_rows()
    row = next(score for score in scores if score["case_id"] == "val-company-headcount")
    row["retrieved_evidence"].append({
        "doc_id": "invoice_policy",
        "text": CORPUS_BY_ID["invoice_policy"]["text"],
    })
    with pytest.raises(ValueError, match="violates the case role's document permissions"):
        answer_eval.validate_score_rows(CASES, scores, CORPUS)


def test_summary_keeps_split_denominators_and_failure_case_ids():
    scores = _human_score_rows(fail_calibration=True, fail_validation=True)
    score_map = answer_eval.validate_score_rows(CASES, scores, CORPUS)
    summary = answer_eval.summarize_scores(CASES, score_map)
    result = summary["splits"]

    assert summary["schema_version"] == 2
    assert set(result) == {"calibration", "validation"}
    for variant in ("A", "B"):
        assert set(result["calibration"]) == {"A", "B"}
        assert result["calibration"][variant]["answerable_success"] == {
            "numerator": 5,
            "denominator": 6,
            "failed_case_ids": ["cal-travel-city-limit"],
        }
        assert result["validation"][variant]["no_answer_correct_refusal"] == {
            "numerator": 4,
            "denominator": 5,
            "failed_case_ids": ["val-no-founder"],
        }
        assert result["validation"][variant]["answers_with_unsupported_facts"] == {
            "numerator": 1,
            "denominator": 11,
            "case_ids": ["val-no-founder"],
        }
        assert result["validation"][variant]["faithfulness"] == {
            "numerator_supported_claims": 6,
            "denominator_all_factual_claims": 7,
            "unsupported_claim_case_ids": ["val-no-founder"],
        }


def test_summary_separates_variants_without_cross_group_leakage():
    scores = _human_score_rows(variant_failures={
        ("cal-travel-city-limit", "A"),
        ("val-no-founder", "B"),
    })
    result = answer_eval.summarize_scores(
        CASES, answer_eval.validate_score_rows(CASES, scores, CORPUS)
    )["splits"]

    assert result["calibration"]["A"]["answerable_success"] == {
        "numerator": 5,
        "denominator": 6,
        "failed_case_ids": ["cal-travel-city-limit"],
    }
    assert result["calibration"]["B"]["answerable_success"] == {
        "numerator": 6,
        "denominator": 6,
        "failed_case_ids": [],
    }
    assert result["validation"]["A"]["no_answer_correct_refusal"] == {
        "numerator": 5,
        "denominator": 5,
        "failed_case_ids": [],
    }
    assert result["validation"]["B"]["no_answer_correct_refusal"] == {
        "numerator": 4,
        "denominator": 5,
        "failed_case_ids": ["val-no-founder"],
    }
    assert result["validation"]["A"]["answers_with_unsupported_facts"] == {
        "numerator": 0,
        "denominator": 11,
        "case_ids": [],
    }
    assert result["validation"]["B"]["answers_with_unsupported_facts"] == {
        "numerator": 1,
        "denominator": 11,
        "case_ids": ["val-no-founder"],
    }
    assert result["validation"]["A"]["faithfulness"] == {
        "numerator_supported_claims": 6,
        "denominator_all_factual_claims": 6,
        "unsupported_claim_case_ids": [],
    }
    assert result["validation"]["B"]["faithfulness"] == {
        "numerator_supported_claims": 6,
        "denominator_all_factual_claims": 7,
        "unsupported_claim_case_ids": ["val-no-founder"],
    }
    assert result["calibration"]["A"]["cases"] == result["calibration"]["B"]["cases"] == 11


def test_scores_file_cli_prints_separate_split_summaries(tmp_path, capsys):
    answers_path = _write_jsonl(tmp_path / "answers.jsonl", _answer_rows())
    scores_file = tmp_path / "reviewed_scores.jsonl"
    scores_file.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in _human_score_rows()),
        encoding="utf-8",
    )
    assert answer_eval.main([
        "--dry-run",
        "--answers-file", str(answers_path),
        "--scores-file", str(scores_file),
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert set(output["human_score_summary"]["splits"]) == {"calibration", "validation"}
    assert set(output["human_score_summary"]["splits"]["validation"]) == {"A", "B"}
    for variant in ("A", "B"):
        assert output["human_score_summary"]["splits"]["validation"][variant]["answerable_success"] == {
            "numerator": 6,
            "denominator": 6,
            "failed_case_ids": [],
        }


def test_dry_run_has_no_model_imports_or_network_calls(monkeypatch, capsys):
    original_import = builtins.__import__
    forbidden_roots = {"openai", "chromadb", "httpx", "requests", "urllib", "socket"}

    def guarded_import(name, *args, **kwargs):
        if name.split(".", 1)[0] in forbidden_roots:
            raise AssertionError(f"dry-run attempted forbidden import: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert answer_eval.main(["--dry-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "offline_dry_run"
    assert result["live_api_enabled"] is False
    assert result["external_calls"] == 0
    assert result["database_access"] is False
    assert result["dataset"]["cases"] == 22


def test_live_mode_is_not_an_implicit_fallback(capsys):
    with pytest.raises(SystemExit) as exc:
        answer_eval.main([])
    assert exc.value.code == 2
    assert "model requests are disabled by default" in capsys.readouterr().err


def test_template_has_ab_rows_for_each_case():
    template = answer_eval.make_score_template(CASES)
    expected_keys = [
        (case["name"], variant) for case in CASES for variant in ("A", "B")
    ]
    assert len(template) == 44
    assert [(row["case_id"], row["variant"]) for row in template] == expected_keys

    rows = {(row["case_id"], row["variant"]): row for row in template}
    for case in CASES:
        for variant in ("A", "B"):
            row = rows[(case["name"], variant)]
            assert row["split"] == case["split"]
            assert row["case_type"] == case["case_type"]
            assert row["answer"] == ""
            assert row["retrieved_evidence"] == []
            assert row["fact_checks"] == [
                {
                    "fact_id": fact["fact_id"],
                    "covered": None,
                    "evidence_supported": None,
                    "evidence_quotes": [],
                    "notes": "",
                }
                for fact in case["required_facts"]
            ]
            assert row["answer_claims"] == []
            assert row["unsupported_facts"] == []
            assert row["correct_abstention"] is None
            assert row["human_review"] == {
                "status": "pending",
                "primary_reviewer": "",
                "secondary_reviewer": "",
                "adjudication": "",
                "notes": "",
            }


def test_template_file_matches_generated_ab_template():
    template_path = answer_eval.BASE_DIR / "scoring" / "rag_answer_scores.template.jsonl"
    assert answer_eval.read_jsonl(template_path) == answer_eval.make_score_template(CASES)


def test_score_schema_requires_ab_variant():
    schema_path = answer_eval.BASE_DIR / "scoring" / "rag_answer_score.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert "variant" in schema["required"]
    assert schema["properties"]["variant"] == {"enum": ["A", "B"]}
    assert schema["additionalProperties"] is False


def test_score_rows_allow_same_case_across_variants_and_reject_duplicate_pair():
    scores = _human_score_rows()
    score_map = answer_eval.validate_score_rows(CASES, scores, CORPUS)

    assert len(score_map) == 44
    assert ("cal-travel-hotel", "A") in score_map
    assert ("cal-travel-hotel", "B") in score_map

    duplicate = copy.deepcopy(scores[0])
    with pytest.raises(ValueError, match="duplicate score row for case_id/variant"):
        answer_eval.validate_score_rows(CASES, scores + [duplicate], CORPUS)


def test_score_rows_require_valid_variant():
    scores = _human_score_rows()

    missing = copy.deepcopy(scores)
    missing[0].pop("variant")
    with pytest.raises(ValueError, match="variant must be"):
        answer_eval.validate_score_rows(CASES, missing, CORPUS)

    invalid = copy.deepcopy(scores)
    invalid[0]["variant"] = "C"
    with pytest.raises(ValueError, match="variant must be"):
        answer_eval.validate_score_rows(CASES, invalid, CORPUS)


def test_score_rows_reject_wrong_split_or_case_type_for_each_variant():
    scores = _human_score_rows()
    row = next(
        score
        for score in scores
        if score["case_id"] == "cal-travel-hotel" and score["variant"] == "A"
    )
    row["split"] = "validation"
    with pytest.raises(ValueError, match="score split/type does not match case dataset"):
        answer_eval.validate_score_rows(CASES, scores, CORPUS)

    row["split"] = "calibration"
    row["case_type"] = "no_answer"
    with pytest.raises(ValueError, match="score split/type does not match case dataset"):
        answer_eval.validate_score_rows(CASES, scores, CORPUS)


def test_score_rows_require_both_variants_for_each_case():
    scores = [
        row
        for row in _human_score_rows()
        if not (row["case_id"] == "cal-travel-hotel" and row["variant"] == "B")
    ]
    with pytest.raises(ValueError, match="missing score rows: cal-travel-hotel/B"):
        answer_eval.validate_score_rows(CASES, scores, CORPUS)


def test_regression_fact_order_still_enforced():
    scores = _human_score_rows()
    row = next(
        score
        for score in scores
        if score["case_id"] == "cal-travel-hotel" and score["variant"] == "B"
    )
    row["fact_checks"][0]["fact_id"] = "wrong_fact"
    with pytest.raises(ValueError, match="fact_checks must match required facts in order"):
        answer_eval.validate_score_rows(CASES, scores, CORPUS)


def test_regression_human_review_still_required():
    scores = _human_score_rows()
    row = next(
        score
        for score in scores
        if score["case_id"] == "cal-travel-hotel" and score["variant"] == "A"
    )
    row["human_review"]["status"] = "pending"
    with pytest.raises(ValueError, match="completed scores require human_review status reviewed/adjudicated"):
        answer_eval.validate_score_rows(CASES, scores, CORPUS)


def test_answer_capture_missing_file_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="cannot read"):
        answer_eval.load_answer_capture(CASES, tmp_path / "missing.jsonl")


def test_answer_capture_invalid_jsonl_is_rejected(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text("{not valid json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        answer_eval.load_answer_capture(CASES, path)


def test_answer_capture_rejects_duplicate_case_variant_key(tmp_path):
    rows = _answer_rows()
    rows.append(copy.deepcopy(rows[0]))
    with pytest.raises(ValueError, match="duplicate answer row for case_id/variant"):
        _load_capture(tmp_path, rows)


def test_answer_capture_requires_all_44_ab_rows(tmp_path):
    rows = [
        row
        for row in _answer_rows()
        if not (row["case_id"] == "cal-travel-hotel" and row["variant"] == "B")
    ]
    with pytest.raises(ValueError, match="missing answer rows: cal-travel-hotel/B"):
        _load_capture(tmp_path, rows)


def test_answer_capture_rejects_reordered_rows(tmp_path):
    rows = _answer_rows()
    rows[0], rows[2] = rows[2], rows[0]
    with pytest.raises(ValueError, match="must follow dataset order"):
        _load_capture(tmp_path, rows)


@pytest.mark.parametrize("status", ["failed", "skipped", "skipped_budget_exhausted"])
def test_answer_capture_rejects_non_completed_status(tmp_path, status):
    rows = _answer_rows()
    rows[0]["status"] = status
    with pytest.raises(ValueError, match="must be 'completed'"):
        _load_capture(tmp_path, rows)


def test_answer_capture_rejects_invalid_variant_and_unknown_case(tmp_path):
    rows = _answer_rows()
    rows[0]["variant"] = "C"
    with pytest.raises(ValueError, match="variant must be 'A' or 'B'"):
        _load_capture(tmp_path, rows)

    rows = _answer_rows()
    rows[0]["case_id"] = "unknown-case"
    with pytest.raises(ValueError, match="unknown case_id"):
        _load_capture(tmp_path, rows)


def test_answer_capture_rejects_empty_answer_and_doc_id(tmp_path):
    rows = _answer_rows()
    rows[0]["answer"] = "   "
    with pytest.raises(ValueError, match="answer must be a non-empty string"):
        _load_capture(tmp_path, rows)

    rows = _answer_rows()
    rows[0]["retrieved_evidence"][0]["doc_id"] = ""
    with pytest.raises(ValueError, match="doc_id must be a non-empty string"):
        _load_capture(tmp_path, rows)

    rows = _answer_rows()
    rows[0]["retrieved_evidence"][0]["text"] = ""
    with pytest.raises(ValueError, match="text must be a non-empty string"):
        _load_capture(tmp_path, rows)


def test_answer_capture_projects_evidence_and_records_sha256(tmp_path):
    path, (answer_map, binding) = _load_capture(tmp_path)

    assert len(answer_map) == 44
    assert binding == {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "expected_rows": 44,
        "completed_rows": 44,
        "status": "verified",
    }
    key = ("cal-travel-hotel", "A")
    assert answer_map[key]["retrieved_evidence"] == [{
        "doc_id": "travel_policy",
        "text": CORPUS_BY_ID["travel_policy"]["text"],
    }]


def test_score_template_prefills_answers_and_evidence_only(tmp_path):
    _path, (answer_map, _binding) = _load_capture(tmp_path)
    template = answer_eval.make_score_template(CASES, answer_map)
    rows = {(row["case_id"], row["variant"]): row for row in template}

    assert len(template) == 44
    for key, captured in answer_map.items():
        row = rows[key]
        assert row["answer"] == captured["answer"]
        assert row["retrieved_evidence"] == captured["retrieved_evidence"]
        assert all(
            check["covered"] is None
            and check["evidence_supported"] is None
            and check["evidence_quotes"] == []
            for check in row["fact_checks"]
        )
        assert row["answer_claims"] == []
        assert row["unsupported_facts"] == []
        assert row["correct_abstention"] is None
        assert row["human_review"]["status"] == "pending"


def test_cli_answers_file_prefills_template_and_reports_binding(tmp_path, capsys):
    answers_path = _write_jsonl(tmp_path / "answers.jsonl", _answer_rows())
    template_path = tmp_path / "scores.jsonl"

    assert answer_eval.main([
        "--answers-file", str(answers_path),
        "--write-score-template", str(template_path),
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["answer_binding"]["status"] == "verified"
    assert output["answer_binding"]["sha256"] == hashlib.sha256(
        answers_path.read_bytes()
    ).hexdigest()

    rows = answer_eval.read_jsonl(template_path)
    assert len(rows) == 44
    assert all(row["answer"] for row in rows)
    assert all(row["human_review"]["status"] == "pending" for row in rows)


def test_cli_answers_file_binds_scores_and_summary(tmp_path, capsys):
    answers_path = _write_jsonl(tmp_path / "answers.jsonl", _answer_rows())
    scores_path = _write_jsonl(tmp_path / "scores.jsonl", _human_score_rows())

    assert answer_eval.main([
        "--answers-file", str(answers_path),
        "--scores-file", str(scores_path),
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["answer_binding"]["status"] == "verified"
    assert output["human_score_summary"]["answer_binding"] == output["answer_binding"]


def test_cli_scores_file_requires_answers_file(tmp_path, capsys):
    scores_path = _write_jsonl(tmp_path / "scores.jsonl", _human_score_rows())
    with pytest.raises(SystemExit) as exc:
        answer_eval.main(["--dry-run", "--scores-file", str(scores_path)])
    assert exc.value.code == 2
    assert "--scores-file requires --answers-file" in capsys.readouterr().err


def test_cli_score_summary_file_persists_both_bindings(tmp_path, capsys):
    answers_path = _write_jsonl(tmp_path / "answers.jsonl", _answer_rows())
    scores_path = _write_jsonl(tmp_path / "scores.jsonl", _human_score_rows())
    summary_path = tmp_path / "score_summary.json"

    assert answer_eval.main([
        "--answers-file", str(answers_path),
        "--scores-file", str(scores_path),
        "--score-summary-file", str(summary_path),
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["score_summary_written"] == str(summary_path.resolve())

    persisted = json.loads(summary_path.read_text(encoding="utf-8"))
    assert persisted == output["human_score_summary"]
    assert persisted["answer_binding"]["sha256"] == hashlib.sha256(
        answers_path.read_bytes()
    ).hexdigest()
    assert persisted["score_binding"] == {
        "path": str(scores_path),
        "sha256": hashlib.sha256(scores_path.read_bytes()).hexdigest(),
        "expected_rows": 44,
        "scored_rows": 44,
        "status": "verified",
    }

    with pytest.raises(SystemExit) as exc:
        answer_eval.main([
            "--answers-file", str(answers_path),
            "--scores-file", str(scores_path),
            "--score-summary-file", str(summary_path),
        ])
    assert exc.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert json.loads(summary_path.read_text(encoding="utf-8")) == persisted


def test_cli_score_summary_file_requires_scores_file(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        answer_eval.main(["--dry-run", "--score-summary-file", str(tmp_path / "s.json")])
    assert exc.value.code == 2
    assert "--score-summary-file requires --scores-file" in capsys.readouterr().err


def test_score_template_header_records_answer_binding(tmp_path, capsys):
    answers_path = _write_jsonl(tmp_path / "answers.jsonl", _answer_rows())
    template_path = tmp_path / "scores.jsonl"

    assert answer_eval.main([
        "--answers-file", str(answers_path),
        "--write-score-template", str(template_path),
    ]) == 0
    capsys.readouterr()

    lines = template_path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("# answer_binding ")
    binding = json.loads(lines[0][len("# answer_binding "):])
    assert binding["sha256"] == hashlib.sha256(answers_path.read_bytes()).hexdigest()
    rows = answer_eval.read_jsonl(template_path)
    assert len(rows) == 44
    assert all(row["answer"] for row in rows)


def test_cli_rejects_live_combined_with_answers_file(tmp_path, capsys):
    answers_path = _write_jsonl(tmp_path / "answers.jsonl", _answer_rows())
    with pytest.raises(SystemExit) as exc:
        answer_eval.main(["--live", "--answers-file", str(answers_path)])
    assert exc.value.code == 2
    assert "cannot be combined" in capsys.readouterr().err


def test_cli_does_not_implement_allow_partial(capsys):
    with pytest.raises(SystemExit) as exc:
        answer_eval.main(["--dry-run", "--allow-partial"])
    assert exc.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_score_binding_rejects_answer_mismatch_without_leaking_text(tmp_path):
    _path, (answer_map, _binding) = _load_capture(tmp_path)
    scores = _human_score_rows()
    scores[0]["answer"] = "tampered answer text"
    with pytest.raises(ValueError, match="answer does not match captured answers file") as exc:
        answer_eval.validate_score_rows(
            CASES, scores, CORPUS, captured_answers=answer_map
        )
    assert "tampered answer text" not in str(exc.value)


def test_score_binding_rejects_evidence_mismatch_without_leaking_text(tmp_path):
    _path, (answer_map, _binding) = _load_capture(tmp_path)
    scores = _human_score_rows()
    scores[0]["retrieved_evidence"][0]["text"] = "tampered evidence text"
    with pytest.raises(
        ValueError,
        match="retrieved evidence does not exactly match captured answers file",
    ) as exc:
        answer_eval.validate_score_rows(
            CASES, scores, CORPUS, captured_answers=answer_map
        )
    assert "tampered evidence text" not in str(exc.value)


def test_score_binding_rejects_evidence_order_mismatch(tmp_path):
    _path, (answer_map, _binding) = _load_capture(tmp_path)
    key = ("cal-travel-hotel", "A")
    answer_map[key]["retrieved_evidence"] = [
        {"doc_id": "travel_policy", "text": CORPUS_BY_ID["travel_policy"]["text"]},
        {"doc_id": "attendance_policy", "text": CORPUS_BY_ID["attendance_policy"]["text"]},
    ]
    scores = _human_score_rows()
    row = next(
        score
        for score in scores
        if score["case_id"] == key[0] and score["variant"] == key[1]
    )
    row["retrieved_evidence"] = [
        {"doc_id": "attendance_policy", "text": CORPUS_BY_ID["attendance_policy"]["text"]},
        {"doc_id": "travel_policy", "text": CORPUS_BY_ID["travel_policy"]["text"]},
    ]
    with pytest.raises(ValueError, match="content and order"):
        answer_eval.validate_score_rows(
            CASES, scores, CORPUS, captured_answers=answer_map
        )


def test_cli_score_binding_failure_is_clear_and_redacted(tmp_path, capsys):
    answers_path = _write_jsonl(tmp_path / "answers.jsonl", _answer_rows())
    scores = _human_score_rows()
    scores[0]["answer"] = "SECRET ANSWER"
    scores[0]["retrieved_evidence"][0]["text"] = "SECRET EVIDENCE"
    scores_path = _write_jsonl(tmp_path / "scores.jsonl", scores)

    with pytest.raises(SystemExit) as exc:
        answer_eval.main([
            "--dry-run",
            "--answers-file", str(answers_path),
            "--scores-file", str(scores_path),
        ])
    assert exc.value.code == 2
    stderr = capsys.readouterr().err
    assert "does not match captured answers file" in stderr
    assert "SECRET ANSWER" not in stderr
    assert "SECRET EVIDENCE" not in stderr


def test_select_cases_filters_by_split_and_rejects_unknown_scope():
    calibration = answer_eval.select_cases(CASES, "calibration")
    validation = answer_eval.select_cases(CASES, "validation")

    assert len(calibration) == 11
    assert len(validation) == 11
    assert all(case["split"] == "calibration" for case in calibration)
    assert all(case["split"] == "validation" for case in validation)
    assert [case["name"] for case in calibration] == [
        case["name"] for case in CASES if case["split"] == "calibration"
    ]
    assert answer_eval.select_cases(CASES, "all") == CASES
    with pytest.raises(ValueError, match="split must be one of"):
        answer_eval.select_cases(CASES, "holdout")


def test_validate_cases_still_requires_the_full_22_case_dataset():
    with pytest.raises(ValueError, match="expected 22 cases"):
        answer_eval.validate_cases(
            answer_eval.select_cases(CASES, "calibration"), CORPUS
        )


def test_cli_defaults_to_all_splits_and_reports_scope(capsys):
    assert answer_eval.main(["--dry-run"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["split"] == "all"
    assert output["selected_cases"] == 22
    assert output["dataset"]["cases"] == 22


def test_cli_rejects_unknown_split_choice(capsys):
    with pytest.raises(SystemExit) as exc:
        answer_eval.main(["--dry-run", "--split", "holdout"])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize("split", ["calibration", "validation"])
def test_cli_split_binds_only_that_split_answers(tmp_path, capsys, split):
    answers_path = _write_jsonl(
        tmp_path / "answers.jsonl", _answer_rows(split=split)
    )
    assert answer_eval.main([
        "--dry-run",
        "--split", split,
        "--answers-file", str(answers_path),
    ]) == 0
    output = json.loads(capsys.readouterr().out)

    assert output["split"] == split
    assert output["selected_cases"] == 11
    binding = output["answer_binding"]
    assert binding["status"] == "verified"
    assert binding["expected_rows"] == 22
    assert binding["completed_rows"] == 22
    assert binding["sha256"] == hashlib.sha256(answers_path.read_bytes()).hexdigest()


def test_cli_split_calibration_rejects_validation_answer_rows(tmp_path, capsys):
    answers_path = _write_jsonl(tmp_path / "answers.jsonl", _answer_rows())
    with pytest.raises(SystemExit) as exc:
        answer_eval.main([
            "--dry-run",
            "--split", "calibration",
            "--answers-file", str(answers_path),
        ])
    assert exc.value.code == 2
    assert "unknown case_id" in capsys.readouterr().err


def test_cli_default_all_rejects_calibration_only_answer_rows(tmp_path, capsys):
    answers_path = _write_jsonl(
        tmp_path / "answers.jsonl", _answer_rows(split="calibration")
    )
    with pytest.raises(SystemExit) as exc:
        answer_eval.main(["--dry-run", "--answers-file", str(answers_path)])
    assert exc.value.code == 2
    assert "missing answer rows" in capsys.readouterr().err


def test_answer_capture_split_rows_still_follow_dataset_order(tmp_path):
    rows = _answer_rows(split="calibration")
    rows[0], rows[2] = rows[2], rows[0]
    path = _write_jsonl(tmp_path / "answers.jsonl", rows)
    with pytest.raises(ValueError, match="must follow dataset order"):
        answer_eval.load_answer_capture(
            answer_eval.select_cases(CASES, "calibration"), path
        )


def test_cli_split_calibration_writes_22_row_score_template(tmp_path, capsys):
    answers_path = _write_jsonl(
        tmp_path / "answers.jsonl", _answer_rows(split="calibration")
    )
    template_path = tmp_path / "scores.jsonl"

    assert answer_eval.main([
        "--dry-run",
        "--split", "calibration",
        "--answers-file", str(answers_path),
        "--write-score-template", str(template_path),
    ]) == 0
    capsys.readouterr()

    rows = answer_eval.read_jsonl(template_path)
    assert len(rows) == 22
    assert {row["split"] for row in rows} == {"calibration"}
    assert all(row["answer"] for row in rows)
    assert all(row["human_review"]["status"] == "pending" for row in rows)


@pytest.mark.parametrize(
    "split, failing_case, metric",
    [
        ("calibration", "cal-travel-city-limit", "answerable_success"),
        ("validation", "val-no-founder", "no_answer_correct_refusal"),
    ],
)
def test_cli_split_summary_contains_only_the_selected_split(
    tmp_path, capsys, split, failing_case, metric
):
    answers_path = _write_jsonl(
        tmp_path / "answers.jsonl", _answer_rows(split=split)
    )
    scores_path = _write_jsonl(
        tmp_path / "scores.jsonl",
        _human_score_rows(
            split=split,
            fail_calibration=split == "calibration",
            fail_validation=split == "validation",
        ),
    )

    assert answer_eval.main([
        "--dry-run",
        "--split", split,
        "--answers-file", str(answers_path),
        "--scores-file", str(scores_path),
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    summary = output["human_score_summary"]

    assert set(summary["splits"]) == {split}
    assert set(summary["splits"][split]) == {"A", "B"}
    assert summary["score_binding"]["expected_rows"] == 22
    assert summary["score_binding"]["scored_rows"] == 22
    for variant in ("A", "B"):
        assert summary["splits"][split][variant][metric] == {
            "numerator": 4 if metric == "no_answer_correct_refusal" else 5,
            "denominator": 5 if metric == "no_answer_correct_refusal" else 6,
            "failed_case_ids": [failing_case],
        }
