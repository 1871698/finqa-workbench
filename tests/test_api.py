import json
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from finqa_workbench.api import app


@pytest.mark.parametrize("auto", [False, True])
def test_fragment_chinese_and_english_pair(monkeypatch, auto):
    english = "By what percentage did total stock-based compensation expense increase from 2009 to 2010?"
    chinese = "2010 年股票薪酬费用总额比 2009 年增长了百分之多少？"
    calls = []

    def complete(item, builder):
        request = builder(item, "offline-test")
        name = request["response_format"]["json_schema"]["name"]
        calls.append(name)
        if name == "finqa_query_translation":
            assert request["messages"][1]["content"] == chinese
            return json.dumps({"query": english})
        chinese_request = item["question"] == chinese
        assert ("in Chinese" in request["messages"][0]["content"]) == chinese_request
        assert json.loads(request["messages"][1]["content"])["question"] == item["question"]
        if auto:
            return json.dumps({"plan": {"operation": "percent_change", "first_cell": "table_5:1",
                                        "second_cell": "table_5:2"}, "reason": "比较两年费用" if chinese_request else "Compare years"})
        return json.dumps({"status": "answered", "answer": "增长约 5.74%" if chinese_request else "Up about 5.74%",
                           "citations": ["table_5"]})

    monkeypatch.setattr("finqa_workbench.model_client.complete", complete)
    with TestClient(app) as client:
        bodies = []
        for question in (english, chinese):
            response = client.post("/qa/fragment", json={"fragment_id": "AON/2010/page_115.pdf-4",
                                                        "question": question, "auto_calculate": auto})
            assert response.status_code == 200
            bodies.append(response.json())
    en, zh = bodies
    target = "finqa_calculation_plan" if auto else "finqa_answer"
    assert calls == [target, "finqa_query_translation", target]
    assert en["evidence"] == zh["evidence"] and zh["retrieval_query"] == english
    if auto:
        assert en["calculation"] == zh["calculation"]
        assert round(Decimal(zh["calculation"]["result"]), 2) == Decimal("5.74")
        assert zh["reason"] == "比较两年费用"
    else:
        assert en["source_anchors"] == zh["source_anchors"]
        assert zh["answer"] == "增长约 5.74%"


def test_fragment_rejects_invalid_translation(monkeypatch):
    monkeypatch.setattr("finqa_workbench.model_client.complete", lambda *_: '{"query":"不能用于检索"}')
    response = TestClient(app).post("/qa/fragment", json={
        "fragment_id": "AON/2010/page_115.pdf-4", "question": "增长多少？",
    })
    assert response.status_code == 502


@pytest.mark.parametrize("has_evidence", [True, False])
def test_fragment_fallback_stays_in_selected_fragment(monkeypatch, has_evidence):
    selected = {"pre_text": ["Revenue was $20 million."], "post_text": [], "table": [["Metric"]]}
    other = {"pre_text": ["CEO salary was $5 million."], "post_text": [], "table": [["Metric"]]}
    monkeypatch.setattr("finqa_workbench.api.load_fragments", lambda: {"selected": selected, "other": other})
    question = "收入是多少？" if has_evidence else "CEO 的工资是多少？"
    translated = "What was revenue?" if has_evidence else "What was the CEO salary?"

    def complete(item, builder):
        request = builder(item, "offline-test")
        name = request["response_format"]["json_schema"]["name"]
        if name == "finqa_query_translation":
            return json.dumps({"query": translated})
        assert name == "finqa_answer"
        assert json.loads(request["messages"][1]["content"]) == {
            "question": question,
            "evidence": [{"key": "text_0", "text": "Revenue was $20 million."},
                         {"key": "table_0", "text": "Metric"}],
        }
        return json.dumps({
            "status": "answered" if has_evidence else "insufficient_evidence",
            "answer": "收入为 2000 万美元。" if has_evidence else "片段没有提供 CEO 的工资。",
            "citations": ["text_0"] if has_evidence else [],
        })

    monkeypatch.setattr("finqa_workbench.model_client.complete", complete)
    response = TestClient(app).post("/qa/fragment", json={
        "fragment_id": "selected", "question": question,
        "auto_calculate": True, "fallback_to_answer": True,
    })
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == ("answered" if has_evidence else "insufficient_evidence")
    assert body["calculation_fallback"]["status"] == "no_plan"
    assert body["source_anchors"] == (["selected-text_0"] if has_evidence else [])


def test_fragment_question_retrieves_using_the_supplied_question(monkeypatch):
    record = {"pre_text": ["Rental expense was $20 million.", "Revenue was $50 million."],
              "post_text": [], "table": [["Metric", "Amount"]]}
    monkeypatch.setattr("finqa_workbench.api.load_fragments", lambda: {"report.pdf-1": record})

    def ask(item):
        evidence = item["retrieved"][0]
        return {"status": "answered", "answer": evidence["text"], "citations": [evidence["key"]]}

    monkeypatch.setattr("finqa_workbench.api.ask_model", ask)
    with TestClient(app) as client:
        for question, key in [("Rental expense?", "text_0"), ("Revenue?", "text_1")]:
            response = client.post("/qa/fragment", json={"fragment_id": "report.pdf-1", "question": question})
            assert response.status_code == 200
            body = response.json()
            assert body["id"] == "report.pdf-1" and body["question"] == question
            assert body["citations"] == [key]
            assert body["evidence"][0]["source_anchor"] == f"report.pdf-1-{key}"


@pytest.mark.parametrize(
    ("fragment_id", "question", "status"),
    [("missing", "Revenue?", 404), (" ", "Revenue?", 422), ("report.pdf-1", " ", 422)],
)
def test_fragment_question_rejects_invalid_input(monkeypatch, fragment_id, question, status):
    monkeypatch.setattr("finqa_workbench.api.load_fragments", lambda: {})
    response = TestClient(app).post("/qa/fragment", json={"fragment_id": fragment_id, "question": question})
    assert response.status_code == status


def test_aon_calculation():
    response = TestClient(app).post("/qa", json={
        "sample": 6,
        "calculation": {"operation": "percent_change", "cells": ["table_5:1", "table_5:2"], "unit_source": "text_8"},
    })
    assert response.status_code == 200
    result = response.json()["calculation"]
    assert round(float(result["result"]), 2) == 5.74
    assert result["operands"][0]["source_anchor"] == "s6-table_5"


@pytest.mark.parametrize(
    ("sample", "operation", "cells", "result", "unit", "unit_status", "formula"),
    [
        (6, "percent_change", ["table_5:1", "table_5:2"], "5.74", "%", "unconfirmed", "((221) - (209)) ÷ (209) × 100"),
        (10, "multiply", ["table_2:1", "table_2:2"], "14759301.12", "dollars", "verified", "(1583616) × (9.32)"),
        (11, "percent_of", ["table_2:1", "table_4:1"], "7.36", "%", "unconfirmed", "(142.4) ÷ (1934.2) × 100"),
        (12, "divide", ["table_2:1", "table_3:1"], "3.51", "比值", "unconfirmed", "(142.4) ÷ (40.6)"),
        (38, "subtract", ["table_5:1", "table_1:1"], "233629", "thousands of dollars", "verified", "(258800) - (25171)"),
    ],
)
def test_automatic_calculation(monkeypatch, sample, operation, cells, result, unit, unit_status, formula):
    def complete(item, builder):
        request = builder(item, "offline-test")
        model_input = json.loads(request["messages"][1]["content"])
        assert all(cell in model_input["allowed_cells"] for cell in cells)
        return json.dumps({
            "plan": {"operation": operation, "first_cell": cells[0], "second_cell": cells[1]},
            "reason": "Fixed test plan",
        })

    monkeypatch.setattr("finqa_workbench.model_client.complete", complete)
    response = TestClient(app).post("/qa", json={"sample": sample, "auto_calculate": True})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "calculated"
    assert body["plan"] == {"operation": operation, "cells": cells}
    calculation = body["calculation"]
    assert round(Decimal(calculation["result"]), 2) == Decimal(result)
    assert calculation["formula"] == formula
    assert calculation["result_unit"] == unit
    assert calculation["unit_status"] == unit_status
    assert [operand["cell"] for operand in calculation["operands"]] == cells
    anchors = [f"s{sample}-{cell.split(':')[0]}" for cell in cells]
    assert [operand["source_anchor"] for operand in calculation["operands"]] == anchors
    if unit_status == "verified":
        assert [operand["unit_source_anchor"] for operand in calculation["operands"]] == anchors


def test_automatic_calculation_rejects_mismatched_scales(monkeypatch):
    evidence = [{"key": "table_1", "text": "cash 10 2", "source_anchor": "s1-table_1"}]
    sample = {"id": "test", "question": "What is the difference?", "retrieved": evidence}
    record = {"table": [["Metric", "thousands of dollars", "millions of dollars"], ["cash", "10", "2"]]}
    monkeypatch.setattr("finqa_workbench.api.load_samples", lambda: ([sample], {"test": record}))
    monkeypatch.setattr("finqa_workbench.model_client.complete", lambda *_: json.dumps({
        "plan": {"operation": "subtract", "first_cell": "table_1:1", "second_cell": "table_1:2"},
        "reason": "Mismatched units",
    }))
    response = TestClient(app).post("/qa", json={"sample": 1, "auto_calculate": True})
    assert response.status_code == 502
    assert "单位或金额规模不一致" in response.json()["detail"]


def test_no_plan_does_not_execute(monkeypatch):
    monkeypatch.setattr("finqa_workbench.model_client.complete", lambda *_: json.dumps({
        "plan": None, "reason": "The evidence does not support a two-cell calculation.",
    }))

    def unexpected_calculation(*args, **kwargs):
        pytest.fail("The calculator was called without a plan")

    monkeypatch.setattr("finqa_workbench.api.calculate", unexpected_calculation)
    response = TestClient(app).post("/qa", json={"sample": 6, "auto_calculate": True})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "no_plan"
    assert body["plan"] is None
    assert "calculation" not in body


def test_no_plan_falls_back_using_the_same_evidence(monkeypatch):
    items = []

    def complete(item, builder):
        name = builder(item, "offline-test")["response_format"]["json_schema"]["name"]
        items.append(item)
        if name == "finqa_calculation_plan":
            return json.dumps({"plan": None, "reason": "Unsupported calculation"})
        assert name == "finqa_answer"
        return json.dumps({"status": "answered", "answer": "About 5.7%", "citations": ["table_5"]})

    monkeypatch.setattr("finqa_workbench.model_client.complete", complete)
    response = TestClient(app).post(
        "/qa", json={"sample": 6, "auto_calculate": True, "fallback_to_answer": True},
    )
    assert response.status_code == 200
    body = response.json()
    assert len(items) == 2 and items[0] is items[1]
    assert body["status"] == "answered"
    assert body["source_anchors"] == ["s6-table_5"]
    assert body["calculation_fallback"] == {
        "status": "no_plan", "plan": None, "reason": "Unsupported calculation",
    }
    assert "calculation" not in body


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        ({"fallback_to_answer": True}, 422),
        ({"auto_calculate": True, "fallback_to_answer": True}, 502),
    ],
)
def test_fallback_does_not_mask_invalid_requests_or_plans(monkeypatch, payload, status):
    def complete(item, builder):
        assert builder(item, "offline-test")["response_format"]["json_schema"]["name"] == "finqa_calculation_plan"
        return json.dumps({
            "plan": {"operation": "divide", "first_cell": "table_5:1", "second_cell": "table_99:1"},
            "reason": "Invalid plan",
        })

    monkeypatch.setattr("finqa_workbench.model_client.complete", complete)
    response = TestClient(app).post("/qa", json={"sample": 6, **payload})
    assert response.status_code == status


def test_default_question_keeps_structured_answer(monkeypatch):
    def complete(item, builder):
        request = builder(item, "offline-test")
        assert request["response_format"]["json_schema"]["name"] == "finqa_answer"
        return json.dumps({"status": "answered", "answer": "About 5.7%", "citations": ["table_5"]})

    monkeypatch.setattr("finqa_workbench.model_client.complete", complete)
    response = TestClient(app).post("/qa", json={"sample": 6})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["answer"] == "About 5.7%"
    assert body["source_anchors"] == ["s6-table_5"]
    assert "plan" not in body


@pytest.mark.parametrize(
    ("mode", "expected_status"),
    [("auto_calculate", "calculated"), ("plan_only", "planned")],
)
def test_text_sum_uses_distinct_original_positions(monkeypatch, mode, expected_status):
    text = "Amortization was $12 million, $4 million and $4 million in 2018, 2017 and 2016."
    evidence = [{"key": "text_0", "text": text, "source_anchor": "s1-text_0"}]
    item = {"id": "test", "question": "What was the total amortization?", "retrieved": evidence}
    monkeypatch.setattr("finqa_workbench.api.load_samples", lambda: ([item], {"test": {"table": [["Header"]]}}))

    def complete(item, builder):
        request = builder(item, "offline-test")
        amounts = json.loads(request["messages"][1]["content"])["allowed_text_amounts"]
        assert [amount["value"] for amount in amounts.values()] == ["12", "4", "4"]
        return json.dumps({"plan": {"operation": "sum", "references": list(amounts)}, "reason": "Three periods"})

    monkeypatch.setattr("finqa_workbench.model_client.complete", complete)
    payload = {"sample": 1, mode: True}
    if mode == "auto_calculate":
        payload["fallback_to_answer"] = True
    response = TestClient(app).post("/qa", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == expected_status
    assert "calculation_fallback" not in body
    assert len(set(body["plan"]["references"])) == 3
    if mode == "plan_only":
        assert "calculation" not in body
        return
    result = body["calculation"]
    assert result["result"] == "20"
    assert result["result_unit"] == "millions of dollars"
    assert result["formula"] == "(12) + (4) + (4)"
    assert all(text[op["start"]:op["end"]] == op["raw"] for op in result["operands"])
    assert all(op["source_anchor"] == "s1-text_0" for op in result["operands"])


@pytest.mark.parametrize("problem", ["repeated", "missing", "mixed_scale"])
def test_text_sum_rejects_unvalidated_operands(monkeypatch, problem):
    evidence = [{"key": "text_0", "text": "$1 million and $2 thousand", "source_anchor": "s1-text_0"}]
    item = {"id": "test", "question": "What was the total?", "retrieved": evidence}
    monkeypatch.setattr("finqa_workbench.api.load_samples", lambda: ([item], {"test": {"table": [["Header"]]}}))

    def complete(item, builder):
        request = builder(item, "offline-test")
        references = list(json.loads(request["messages"][1]["content"])["allowed_text_amounts"])
        if problem == "repeated":
            references[1] = references[0]
        if problem == "missing":
            references[1] = "text_99:0-4"
        return json.dumps({"plan": {"operation": "sum", "references": references}, "reason": "Invalid inputs"})

    monkeypatch.setattr("finqa_workbench.model_client.complete", complete)
    response = TestClient(app).post("/qa", json={"sample": 1, "auto_calculate": True})
    assert response.status_code == 502


@pytest.mark.parametrize(
    ("sample", "values", "total", "average"),
    [(36, ["241", "250", "205"], "696", "232"), (45, ["82", "91"], "173", "86.5")],
)
def test_text_average_returns_sum_and_divisor(monkeypatch, sample, values, total, average):
    def complete(item, builder):
        request = builder(item, "offline-test")
        amounts = json.loads(request["messages"][1]["content"])["allowed_text_amounts"]
        for key in ("text_12", "text_0"):
            selected = {reference: amount for reference, amount in amounts.items()
                        if amount["evidence_key"] == key}
            if [amount["value"] for amount in selected.values()] == values:
                break
        else:
            pytest.fail("Expected text amounts not offered to model")
        return json.dumps({"plan": {"operation": "average", "references": list(selected)}, "reason": "Average"})

    monkeypatch.setattr("finqa_workbench.model_client.complete", complete)
    response = TestClient(app).post("/qa", json={"sample": sample, "auto_calculate": True})
    assert response.status_code == 200
    result = response.json()["calculation"]
    assert result["result"] == average
    assert result["result_unit"] == "millions of dollars"
    assert result["steps"] == [
        {"operation": "sum", "result": total},
        {"operation": "divide", "divisor": len(values), "result": average},
    ]
