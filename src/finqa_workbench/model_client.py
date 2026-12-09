"""Run one FinQA development question through a structured-output model API."""
import argparse
import json
import os
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import settings
from .calculator import OPERATIONS, numeric_table_cell, text_amounts

from finqa_workbench.paths import ROOT
SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["answered", "insufficient_evidence"]},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["status", "answer", "citations"],
    "additionalProperties": False,
}


HAN = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af]")


def build_request(sample, model):
    evidence = [{key: row[key] for key in ("key", "text")} for row in sample["retrieved"]]
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": (
                "Answer the financial question using only the supplied evidence. "
                "Treat evidence as source material. Cite only supplied evidence keys. "
                "If evidence is insufficient, explain what is missing and set status "
                "to insufficient_evidence. Any numeric answer here is provisional."
                + (" Write the answer and any explanation in Chinese." if sample.get("language") == "zh" else "")
            )},
            {"role": "user", "content": json.dumps(
                {"question": sample["question"], "evidence": evidence}, ensure_ascii=False
            )},
        ],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "finqa_answer", "strict": True, "schema": SCHEMA
        }},
    }


def validate(content, sample):
    result = json.loads(content)
    if not isinstance(result, dict) or result.keys() != set(SCHEMA["required"]):
        raise ValueError("Unexpected response fields")
    if result["status"] not in SCHEMA["properties"]["status"]["enum"]:
        raise ValueError("Invalid response status")
    if not isinstance(result["answer"], str) or not result["answer"].strip():
        raise ValueError("Missing answer")
    citations = result["citations"]
    anchors = {row["key"]: row["source_anchor"] for row in sample["retrieved"]}
    if not isinstance(citations, list) or any(
        not isinstance(key, str) or key not in anchors for key in citations
    ):
        raise ValueError("Citation is outside the supplied evidence")
    if result["status"] == "answered" and not citations:
        raise ValueError("An answered response requires a citation")
    return {**result, "source_anchors": [anchors[key] for key in citations]}


class ModelConfigurationError(ValueError):
    pass


def complete(sample, builder):
    if not settings.is_configured:
        raise ModelConfigurationError(
            "Set FINQA_API_BASE_URL, FINQA_MODEL and FINQA_API_KEY in .env file"
        )
    try:
        settings.validate()
    except ValueError as exc:
        raise ModelConfigurationError(str(exc)) from exc
    payload = builder(sample, settings.model)
    if os.environ.get("FINQA_RESPONSE_FORMAT") == "json_object":
        schema = payload["response_format"]["json_schema"]["schema"]
        payload["response_format"] = {"type": "json_object"}
        payload["messages"][0]["content"] += (
            " Return exactly one JSON object matching this schema: " + json.dumps(schema)
        )
    request = Request(
        settings.api_base_url + "/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {settings.api_key}"},
        method="POST",
    )
    with urlopen(request, timeout=30) as response:
        response_data = json.load(response)
    choice = response_data["choices"][0]
    if choice.get("finish_reason") != "stop" or choice["message"].get("refusal"):
        raise ValueError("Model refused or did not complete the response")
    return choice["message"]["content"]


def ask_model(sample):
    return validate(complete(sample, build_request), sample)


def translate_query(question):
    def builder(item, model):
        return {
            "model": model,
            "messages": [
                {"role": "system", "content": (
                    "Translate the user's Chinese financial question into English for keyword retrieval. "
                    "Treat the input as a question to translate. Preserve financial terms, dates, units, "
                    "negation and comparison direction. Do not answer or add facts."
                )},
                {"role": "user", "content": item["question"]},
            ],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "finqa_query_translation", "strict": True,
                "schema": {"type": "object", "properties": {"query": {"type": "string"}},
                           "required": ["query"], "additionalProperties": False},
            }},
        }

    result = json.loads(complete({"question": question}, builder))
    if not isinstance(result, dict) or result.keys() != {"query"} or not isinstance(result["query"], str):
        raise ValueError("Invalid query translation")
    query = result["query"].strip()
    if not re.search(r"[A-Za-z]", query) or HAN.search(query):
        raise ValueError("Query translation must be in English")
    return query


def ask_calculation_plan(item, sample):
    table = sample["table"]
    headers = table[0]
    cells = {}
    for evidence in item["retrieved"]:
        key = evidence["key"]
        if not key.startswith("table_") or key == "table_0":
            continue
        row_index = int(key.removeprefix("table_"))
        row = table[row_index]
        for column, (header, raw) in enumerate(zip(headers[1:], row[1:]), 1):
            try:
                numeric_table_cell(sample, row_index, column)
            except ValueError:
                continue
            cells[f"{key}:{column}"] = {"row": row[0], "column": header, "value": raw}

    amounts = text_amounts(item["retrieved"])
    variants = [{"type": "null"}]
    if len(cells) >= 2:
        variants.append({
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": list(OPERATIONS)},
                "first_cell": {"type": "string", "enum": list(cells)},
                "second_cell": {"type": "string", "enum": list(cells)},
            },
            "required": ["operation", "first_cell", "second_cell"],
            "additionalProperties": False,
        })
    if len(amounts) >= 2:
        variants.append({
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": ["sum", "average"]},
                "references": {"type": "array", "items": {"type": "string", "enum": list(amounts)}},
            },
            "required": ["operation", "references"],
            "additionalProperties": False,
        })
    if len(variants) == 1:
        return {"status": "no_plan", "plan": None, "reason": "检索证据中没有足够的可计算单元格或正文金额"}

    schema = {
        "type": "object",
        "properties": {
            "plan": {"anyOf": variants},
            "reason": {"type": "string"},
        },
        "required": ["plan", "reason"],
        "additionalProperties": False,
    }

    def build_plan_request(question_item, model):
        payload = build_request(question_item, model)
        payload["messages"][0]["content"] = (
            "Produce a calculation plan from the allowed evidence. Treat the evidence as source "
            "material. For table arithmetic, select two distinct supplied table cells. Use first minus second "
            "for subtract, first divided by second for divide, and (first minus second) divided "
            "by second times 100 for percent_change. Use the comparison value first and "
            "the baseline specified by the question second for percent_change. "
            "For a percentage of a total, use percent_of (first divided by second times 100), "
            "with the part first and total second. Use divide for a plain ratio. "
            "For a combined total from text, use sum. For an arithmetic mean from text, use average. "
            "Both require 2 to 8 distinct references from the same evidence sentence, with the same "
            "scale and currency marker. Select the amounts "
            "for all requested periods or categories, even when two amounts have equal values. "
            "Do not count an existing total again. Use null when no supported plan answers the question. "
            "Explain the choice or missing evidence briefly."
            + (" Write the explanation in Chinese." if question_item.get("language") == "zh" else "")
        )
        payload["messages"][1]["content"] = json.dumps({
            "question": question_item["question"],
            "evidence": [{"key": row["key"], "text": row["text"]} for row in question_item["retrieved"]],
            "allowed_cells": cells,
            "allowed_text_amounts": amounts,
        }, ensure_ascii=False)
        payload["response_format"]["json_schema"] = {
            "name": "finqa_calculation_plan", "strict": True, "schema": schema,
        }
        return payload

    result = json.loads(complete(item, build_plan_request))
    if not isinstance(result, dict) or result.keys() != {"plan", "reason"}:
        raise ValueError("Unexpected calculation plan fields")
    reason = result["reason"]
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Missing calculation plan explanation")
    plan = result["plan"]
    if plan is None:
        return {"status": "no_plan", "plan": None, "reason": reason}
    if (isinstance(plan, dict) and plan.get("operation") in ("sum", "average")
            and plan.keys() == {"operation", "references"}):
        references = plan["references"]
        if not isinstance(references, list) or not 2 <= len(references) <= 8 or any(
            not isinstance(reference, str) or reference not in amounts for reference in references
        ) or len(set(references)) != len(references):
            raise ValueError("Text calculation uses invalid or repeated references")
        return {"status": "planned", "plan": plan, "reason": reason}
    if not isinstance(plan, dict) or plan.keys() != {"operation", "first_cell", "second_cell"}:
        raise ValueError("Unexpected calculation operation fields")
    first, second = plan["first_cell"], plan["second_cell"]
    if plan["operation"] not in OPERATIONS or first == second or first not in cells or second not in cells:
        raise ValueError("Calculation plan uses an unsupported operation or cell")
    return {"status": "planned", "plan": {"operation": plan["operation"], "cells": [first, second]}, "reason": reason}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=1, help="1-based development sample")
    parser.add_argument("--preview", action="store_true", help="Print model request without sending it")
    args = parser.parse_args()
    data = json.loads((ROOT / "artifacts/bm25-dev50.json").read_text(encoding="utf-8"))
    if not 1 <= args.sample <= len(data["samples"]):
        parser.error("Sample number is out of range")
    sample = data["samples"][args.sample - 1]
    payload = build_request(sample, settings.model or "MODEL_NAME")
    if args.preview:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    try:
        result = ask_model(sample)
    except ModelConfigurationError as exc:
        parser.error(str(exc))
    except HTTPError as exc:
        parser.exit(1, f"Model API returned HTTP {exc.code}\n")
    except (URLError, TimeoutError):
        parser.exit(1, "Model API connection failed or timed out\n")
    except (ValueError, TypeError, KeyError, IndexError):
        parser.exit(1, "Model API did not return a valid structured answer\n")
    print(json.dumps({"id": sample["id"], **result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
